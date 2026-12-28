"""Qwen3-VL 语言计算。纯文本和图文共用同一个 Transformer 层。"""

import torch

from compute import ops as shared
from compute.qwen_vl.ops import QwenOps

from .embedding import HIDDEN
from .model_loader import LayerWeights


# 本地 Qwen3-VL 8B。对应 CUDA 内核的固定宽度。
LAYERS = tuple(f"model.layers.{i}" for i in range(36))
HEAD_DIM, FFN = 128, 12288
HEADS, KV_HEADS = 32, 8
ROPE_THETA = 5_000_000


class Language:
    def __init__(self):
        self.ops = QwenOps()

    def embedding(self, rows, scales):
        """传入 manager.load_embedding 返回的两个显存视图，返回 BF16 [M,4096]。"""
        with torch.cuda.device(rows.device):
            out = torch.empty_like(rows, dtype=torch.bfloat16)
            self.ops.embedding(rows, scales, out)()
            return out

    @staticmethod
    def rope_table(hidden):
        """纯文本的位置从 0 开始。每个请求生成一次，供全部文本层复用。"""
        pos = torch.arange(hidden.shape[0], dtype=torch.float32, device=hidden.device)
        dims = torch.arange(0, HEAD_DIM, 2, dtype=torch.float32, device=hidden.device)
        angle = torch.outer(pos, 1.0 / (ROPE_THETA ** (dims / HEAD_DIM)))
        return angle.cos(), angle.sin()

    @staticmethod
    def multimodal_rope(hidden, positions, sections):
        """静态图使用交错 MRoPE。文本处三轴编号相同，仍等价于一维 RoPE。"""
        if positions.shape != (3, hidden.shape[0]) or sum(sections) != HEAD_DIM // 2:
            raise ValueError("图文位置表长度或 MRoPE 频率分组不匹配")
        pos = positions.to(device=hidden.device, dtype=torch.float32)
        dims = torch.arange(0, HEAD_DIM, 2, dtype=torch.float32, device=hidden.device)
        freq = 1.0 / (ROPE_THETA ** (dims / HEAD_DIM))
        angle = torch.outer(pos[0], freq)
        # [24,20,20] 对应前 60 个频率按 T/H/W 交错，最后 4 个保留 T。
        for axis in (1, 2):
            cols = slice(axis, 3 * sections[axis], 3)
            angle[:, cols] = torch.outer(pos[axis], freq[cols])
        return angle.cos(), angle.sin()

    @staticmethod
    def merge_images(text, spans, features):
        """按完整序列的位置插入图像特征，保留每张图的起止标记。"""
        parts = []
        cursor = inserted = 0
        for span, image in zip(spans, features, strict=True):
            if image.shape != (span.end - span.start, HIDDEN):
                raise ValueError("视觉 Token 数与分词占位长度不一致")
            split = span.start - inserted
            parts.extend((text[cursor:split], image))
            cursor = split
            inserted += image.shape[0]
        return torch.cat([*parts, text[cursor:]], dim=0)

    @staticmethod
    def add_deepstack(hidden, spans, features):
        """在语言层输出中，只更新各图对应的连续区间。"""
        for span, image in zip(spans, features, strict=True):
            target = hidden[span.start:span.end]
            if image.shape != target.shape:
                raise ValueError("DeepStack 特征与图像 Token 区间不匹配")
            target.add_(image)

    def forward_layer(self, layer: LayerWeights, index: int, hidden, rope):
        """在 manager.schedule_layer 的上下文内调用一次，不保留任何权重引用。"""
        if hidden.ndim != 2 or hidden.shape[1] != HIDDEN or not hidden.is_cuda:
            raise ValueError("文本层需要 GPU 上的 [M,4096] 隐藏状态")
        prefix = LAYERS[index] + "."
        m = hidden.shape[0]

        def weight(name):
            return layer[prefix + name + ".weight"]

        def projection(name):
            w = weight(name)
            scale = layer[prefix + name + ".weight_scale"]
            out = hidden.new_empty((m, w.shape[0]))
            return w, scale, out

        def joined(x, norm, names):
            # 相同输入只旋转和量化一次，多个投影各自写入连续输出。
            self.ops.rms_quantize(x, weight(norm), codes, scales)()
            matrices = [projection(name) for name in names]
            self.ops.gemm_joined(codes, scales, matrices)()
            return tuple(out for _, _, out in matrices)

        def residual(name, inputs, skip):
            w, ws, out = projection(name)
            self.ops.gemm_residual(inputs, w, scales, ws, skip, out)()
            return out

        # 1. QKV → QK Norm + RoPE → 因果 GQA → O 投影及残差。
        codes = hidden.new_empty((m, HIDDEN), dtype=torch.int8)
        scales = hidden.new_empty((m, 1), dtype=torch.float32)
        q, k, v = joined(hidden, "input_layernorm",
                         ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"))
        q, k = shared.qk_rope(q.view(m, HEADS, HEAD_DIM), k.view(m, KV_HEADS, HEAD_DIM),
                              *rope, q_weight=weight("self_attn.q_norm"),
                              k_weight=weight("self_attn.k_norm"))
        attention = shared.attention(q, k, v.view(m, KV_HEADS, HEAD_DIM), causal=True)
        self.ops.convrot_quantize(attention.view(m, HIDDEN), codes, scales)()
        mid = residual("self_attn.o_proj", codes, hidden)
        del q, k, v, attention

        # 2. Gate/Up → SiLU × Up + ConvRot + Quantize → Down 投影及残差。
        gate, up = joined(mid, "post_attention_layernorm", ("mlp.gate_proj", "mlp.up_proj"))
        activated = hidden.new_empty((m, FFN), dtype=torch.int8)
        self.ops.swiglu_quantize(gate, up, activated, scales, threads=768)()
        return residual("mlp.down_proj", activated, mid)

    @staticmethod
    def condition(hidden, drop_prefix: int):
        """最后一层之后保留有效条件，无需最终 RMSNorm 和 lm_head。"""
        if not 0 <= drop_prefix < hidden.shape[0]:
            raise ValueError("无效的系统前缀长度")
        # 切片本身仍持有整层存储。跨阶段只保留有效 Token。
        return hidden[drop_prefix:].clone() if drop_prefix else hidden
