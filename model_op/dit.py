"""DiT 的条件投影、单层前向和输出投影。权重和逐层缓存由 Pipeline 传入。"""

from contextlib import nullcontext

import torch

from compute import ops as shared
from compute.dit.ops import DIM, HEADS, HIDDEN, DiTOps, PrefixKV
from compute.ops import BF, FP, I8

from .dit_layout import Layout


DEPTH = 32
AUX = ("txt_in", "img_in", "time_text_embed", "modulation", "norm_out", "proj_out")
LAYERS = tuple(f"transformer_blocks.{i}" for i in range(DEPTH))


def validate_inputs(width, height, condition, inputs, references, device):
    """进入采样前确认文本条件和各张参考图对应同一份分词结果。"""
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("DiT 输出宽高必须为正的 32 倍数")
    if (condition.shape != (1, inputs.input_ids.numel() - inputs.drop_prefix, HIDDEN)
            or condition.device != device or condition.dtype != BF):
        raise ValueError("Qwen 条件与分词结果、设备或精度不匹配")
    if len(references) != len(inputs.spans):
        raise ValueError("每个图像位置都需要对应的参考图 latent")
    for ref, span in zip(references, inputs.spans):
        if (not isinstance(ref, torch.Tensor) or ref.shape != (4 * span.rows * span.cols, 64)
                or ref.device != device or ref.dtype != BF or not ref.is_contiguous()):
            raise ValueError("参考图需要同设备连续的 BF16 [4 × 视觉 Token 数, 64]")


# ---------- Transformer 主干 ----------

def _attention(ops, x, scale, gate, layout, cache, weight, matrix, rotated, attention_timer):
    prefix = layout.prefix if cache is None else 0
    codes, scales = ops.modulated_input(x, scale, prefix)
    projections = [(*matrix("attn.to_" + name), x.new_empty(x.shape)) for name in "qkv"]
    ops.gemm_joined(codes, scales, projections)()
    q, k, v = (p[2].view(-1, HEADS, DIM) for p in projections)
    del projections, codes, scales

    # 先复用 QK Norm + 相邻通道 RoPE，再按注意力路径准备缓存。
    q, k = shared.qk_rope(q, k, *layout.tables(cache is not None), adjacent=True,
                          q_weight=weight("attn.norm_q"), k_weight=weight("attn.norm_k"))
    # 仅统计注意力及 KV 打包，前后的线性投影、QK Norm 和 RoPE 单独排除。
    with attention_timer():
        y, cache = ops.attention(q, k, v, layout, cache, rotated=rotated)
    del q, k, v
    left = ops.quantize_rows(y.view(-1, HIDDEN))
    del y
    mid = ops.project(left, matrix("attn.to_out.0"), skip=x, gate=gate, prefix=prefix)
    return mid, cache


def _mlp(ops, mid, scale, gate, prefix, matrix, chunk_rows):
    """按 Token 分块。各行 MLP 相互独立，可边计算边将结果写回本层私有残差。"""
    gate_up = matrix("img_mlp.gate_up")
    down = matrix("img_mlp.out")
    for start in range(0, len(mid), chunk_rows):
        x = mid[start:start + chunk_rows]
        count = min(len(x), max(0, prefix - start))
        inputs = ops.modulated_input(x, scale if count else scale[:1], count)
        packed = ops.project(inputs, gate_up)
        del inputs

        q = x.new_empty((len(x), 3 * HIDDEN), dtype=I8)
        s = x.new_empty((len(x), 1), dtype=FP)
        ops.swiglu_quantize(packed, None, q, s, threads=768)()
        del packed
        ops.project((q, s), down, skip=x, gate=gate if count else gate[:1],
                    prefix=count, inplace=True)
        del q, s
    return mid


def forward_block(ops: DiTOps, layer, index: int, hidden, modulation, layout: Layout,
                  cache: PrefixKV | None = None, *, chunk_rows=2048, attention_timer=nullcontext):
    """layer 接受 GPULayer 或含完整原始键名的字典。返回 (本层输出, 本层条件 KV)。"""
    if not 0 <= index < DEPTH or chunk_rows <= 0:
        raise ValueError("需要有效的 DiT 层号和正的 MLP 分块行数")
    prefix = layout.prefix if cache is None else 0
    if hidden.shape != (prefix + layout.target, HIDDEN) or hidden.dtype != BF:
        raise ValueError("首步传入完整序列，复用缓存时只传目标图")
    if len(modulation) != 4 or any(t.shape != (2 if prefix else 1, HIDDEN) for t in modulation):
        raise ValueError("需要注意力及 MLP 的两组 scale 和 gate")
    base = LAYERS[index] + "."

    def weight(name):
        return layer[base + name + ".weight"]

    def matrix(name):
        return weight(name), layer[base + name + ".weight_scale"]

    # 第 0 层用 BF16，后续层的目标图使用旋转 INT8 QK 和 PV。
    scale1, gate1, scale2, gate2 = modulation
    mid, cache = _attention(ops, hidden, scale1, gate1, layout, cache, weight, matrix,
                            rotated=index != 0, attention_timer=attention_timer)
    out = _mlp(ops, mid, scale2, gate2, prefix, matrix, chunk_rows)
    return out, cache


class DiT:
    """单次去噪请求的辅助权重与位置表。主干各层不在这里驻留。"""

    def __init__(self, inputs, target_hw):
        self.ops = DiTOps()
        self.layout = Layout.from_qwen(inputs, target_hw, self.ops)
        self.weights = {}

    def prepare_aux(self, layer):
        """离开 Manager 的权重槽前，把矩阵转为 INT8，归一化向量独立保存。"""
        for key in layer.tensors:
            if not key.endswith(".weight"):
                continue
            w = layer[key]
            if w.dtype != BF or w.ndim not in (1, 2):
                raise ValueError(f"不支持的 DiT 辅助权重 {key}")
            name = key.removesuffix(".weight")
            self.weights[name] = self.ops.quantize_rows(w) if w.ndim == 2 else w.clone()

    def _join_condition(self, condition, references, target):
        """首步投影有效文本，并将图像占位区替换为已投影的参考图 latent。"""
        w, ops = self.weights, self.ops
        x = shared.rms_norm_centered(condition.squeeze(0), w["txt_in.text_norm"])
        x = shared.gelu(ops.linear(x, w["txt_in.in_layer"]), approximate=True)
        text = ops.linear(x, w["txt_in.out_layer"])
        images = [ops.linear(ref, w["img_in"]) for ref in references]
        return self.layout.join(text, images, target)

    def begin_step(self, latents, sigma, condition=None, references=()):
        """首步额外计算固定 t=0 的条件调制，四个向量由所有层共享。"""
        w, ops = self.weights, self.ops
        first = condition is not None
        hidden = ops.linear(latents, w["img_in"])
        if first:
            hidden = self._join_condition(condition, references, hidden)

        t = ops.time_features(sigma, first)
        for i in (1, 2):
            t = shared.silu(ops.linear(t, w[f"time_text_embed.timestep_embedder.linear_{i}"]))
        modulation = ops.split_modulation(ops.linear(t, w["modulation.1"]))
        return hidden, modulation, t

    def end_step(self, hidden, time, latents, sigma, next_sigma):
        """只投影目标图。首步跳过前缀，后续步的 hidden 全部属于目标图。"""
        w, ops = self.weights, self.ops
        scale = ops.linear(time[:1], w["norm_out.linear"])
        target = shared.layer_norm(hidden[-self.layout.target:], scale=scale)
        prediction = ops.linear(target, w["proj_out"])
        return ops.euler(latents, prediction, sigma, next_sigma)
