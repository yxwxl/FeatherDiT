"""Qwen 专用的文本 Embedding 和视觉 QKV 布局转换。"""

import torch

from ..ops import BF, FP, FusionOps, attention, fp8_dtype, fused_attention, qk_rope, quantize_qk


class QwenOps(FusionOps):
    def embedding(self, rows, scales, out):
        m, k = rows.shape
        if m <= 0 or k != 4096 or scales.shape != (m, 1) or out.shape != rows.shape:
            raise ValueError("Embedding 需要权重和输出 [M,4096]、Scale [M,1]")
        return self.bind(self.lib.embedding, (rows, scales, out),
                         (torch.int8, torch.float32, torch.bfloat16), m)

    @staticmethod
    def _vision_bf16(qkv, rope):
        """RTX 30 系复用通用 72 维 RoPE 和非因果注意力，输入输出投影仍用 INT8。"""
        tokens = qkv.shape[0]
        q, k, v = qkv.view(tokens, 3, 16, 72).unbind(dim=1)
        q, k = qk_rope(q.contiguous(), k.contiguous(), *rope)
        return attention(q, k, v.contiguous()).view(tokens, 1152)

    def prepare_qkv(self, x, rope):
        """处理一张图的 [tokens, 3×1152] 投影，返回量化的 Q、K、V.T 及其缩放系数。"""
        n, width = x.shape
        cos, sin = rope
        heads, dim = 16, 72
        if (n <= 0 or width != 3 * heads * dim or cos.shape != (n, dim // 2)
                or sin.shape != cos.shape or not x.is_cuda):
            raise ValueError("需要 CUDA QKV[tokens,3456] 和两张 [tokens,36] 位置表")
        fp8 = fp8_dtype(x.device)

        # 拆分时应用 RoPE，每 64 个 token 统计 K 的和与 V 的绝对值峰值。
        q = x.new_empty((heads, n, dim))
        k = torch.empty_like(q)
        partial = x.new_empty(((n + 63) // 64, heads * dim, 2), dtype=FP)
        self.bind(self.lib.vision_split_rope, (x, cos, sin, q, k, partial),
                  (BF, FP, FP, BF, BF, FP), n)()

        mean = x.new_empty((heads, dim, 1), dtype=FP)
        vs = torch.empty_like(mean)
        self.bind(self.lib.vision_stats, (partial, mean, vs), (FP, FP, FP), n)()

        # V 直接从合并的 QKV 读取，转置和 FP8 转换共用一次写回。
        queries, keys = quantize_qk(q, k, mean)
        vt = x.new_empty((heads, dim, n + (-n % 32)), dtype=fp8)
        self.bind(self.lib.vision_transpose_v, (x, vs, vt), (BF, FP, fp8), n)()
        return queries, keys, (vt, vs)

    def vision_attention(self, qkv, rope):
        """两条路径都返回 [tokens,1152]。支持 FP8 时沿用融合算子。"""
        if not self.lib.has_fp8:
            return self._vision_bf16(qkv, rope)

        queries, keys, values = self.prepare_qkv(qkv, rope)
        heads, _, dim = queries[0].shape
        tokens = qkv.shape[0]
        out = qkv.new_empty((heads, tokens, dim))
        fused_attention(queries, keys, values, out)
        return out.transpose(0, 1).reshape(tokens, heads * dim)
