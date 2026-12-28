"""DiT 的位置表、时间调制和分层条件缓存。所有 CUDA 调用共用 FusionOps。"""

from dataclasses import dataclass

import torch

from compute.ops import BF, FP, I8, FusionOps


HIDDEN, HEADS, DIM = 4096, 32, 128
KV_TILE = 64


@dataclass(frozen=True)
class PrefixKV:
    """单层、单请求的条件缓存。数据和 scale 都有独立存储，不引用临时投影或权重槽。"""
    k: torch.Tensor
    v: torch.Tensor
    ks: torch.Tensor
    vs: torch.Tensor

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.k, self.v, self.ks, self.vs))


class DiTOps(FusionOps):
    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda", torch.cuda.current_device())

    # ---------- 位置、时间与调制 ----------

    def positions(self, segments):
        """每段为 (Token 数, 高, 宽)。文本段的高宽均为零。"""
        n = sum(length for length, _, _ in segments)
        cos = torch.empty((n, DIM // 2), device=self.device, dtype=FP)
        sin = torch.empty_like(cos)
        limits = torch.empty(n, device=self.device, dtype=torch.int32)
        offset = frame = 0
        for count, rows, cols in segments:
            self.bind(self.lib.dit_positions, (cos, sin, limits), (FP, FP, torch.int32),
                      offset, count, frame, rows, cols)()
            offset += count
            frame += max(rows, cols) if rows else count
        return (cos, sin), limits

    def time_features(self, sigma, first):
        """首步同时生成 t=0 的条件行。"""
        rows = 2 if first else 1
        x = torch.empty((rows, 256), device=self.device, dtype=BF)
        self.bind(self.lib.dit_time, (x,), (BF,), rows, float(sigma))()
        return x

    def split_modulation(self, x):
        if x.shape not in ((1, 4 * HIDDEN), (2, 4 * HIDDEN)):
            raise ValueError("期望每个时间步产生四组 4096 维参数")
        out = x.new_empty((4, len(x), HIDDEN))
        self.bind(self.lib.dit_modulation, (x, out), (BF, BF), len(x))()
        return out.unbind(0)

    def modulated_input(self, x, scale, prefix=0):
        """条件与目标各用一个广播向量，避免物化 [tokens,4096] 调制参数。"""
        m, k = x.shape
        if m <= 0 or not 0 <= prefix <= m or k != HIDDEN or scale.shape != (2 if prefix else 1, k):
            raise ValueError("调制参数应按目标、条件排列，每行 4096 维")
        q = x.new_empty(x.shape, dtype=I8)
        s = x.new_empty((m, 1), dtype=FP)
        if prefix:
            self.layer_quantize(x[:prefix], scale[1], q[:prefix], s[:prefix])()
        if prefix < m:
            self.layer_quantize(x[prefix:], scale[0], q[prefix:], s[prefix:])()
        return q, s

    # ---------- 条件缓存和分块因果注意力 ----------

    def pack_heads(self, x, *, rotate=False):
        n = x.shape[0]
        if n <= 0 or x.shape != (n, HEADS, DIM) or x.data_ptr() % 2:
            raise ValueError("K/V 和 Q 需要 [tokens,32,128]")
        q = torch.empty_like(x, dtype=I8)
        scale = x.new_empty((n, HEADS), dtype=FP)
        self.bind(self.lib.dit_pack_heads, (x, q, scale), (BF, I8, FP), n, int(rotate))()
        return q, scale

    def _rotate_v(self, v):
        tiles = (len(v) + KV_TILE - 1) // KV_TILE
        vt = v.new_empty((tiles, HEADS, DIM, KV_TILE), dtype=I8)
        scales = v.new_empty((tiles, HEADS, DIM // 8), dtype=FP)
        self.bind(self.lib.dit_rotate_v, (v, vt, scales), (BF, I8, FP), len(v))()
        return vt, scales

    def attention(self, q, k, v, layout, cache=None, *, rotated):
        """第 0 层用 BF16，其余层对目标图使用双 INT8。条件 KV 只在首步打包。"""
        p, live = layout.prefix, layout.target
        split = p if cache is None else 0
        n = split + live
        if min(p, live) <= 0 or any(t.shape != (n, HEADS, DIM) for t in (q, k, v)):
            raise ValueError("首步需要条件和目标，后续只需要目标 Q/K/V")
        if split and layout.limits.shape != (n,):
            raise ValueError("条件掩码长度不正确")
        if split:
            pk, pks = self.pack_heads(k[:p], rotate=rotated)
            pv, pvs = self._rotate_v(v[:p]) if rotated else self.pack_heads(v[:p])
            cache = PrefixKV(pk, pv, pks, pvs)

        tiles = (p + KV_TILE - 1) // KV_TILE
        v_shape = (tiles, HEADS, DIM, KV_TILE) if rotated else (p, HEADS, DIM)
        vs_shape = (tiles, HEADS, DIM // 8) if rotated else (p, HEADS)
        if (cache.k.shape != (p, HEADS, DIM) or cache.ks.shape != (p, HEADS)
                or cache.v.shape != v_shape or cache.vs.shape != vs_shape
                or any(t.data_ptr() % 16 for t in (cache.k, cache.v, cache.vs, k, v))
                or q.data_ptr() % 4):
            raise ValueError("注意力缓存布局或张量对齐不正确")

        out = torch.empty_like(q)
        if not rotated:
            limits = layout.limits if split else None
            self.bind(self.lib.dit_attention,
                      (q, k[split:], v[split:], None, None, cache.k, cache.v,
                       cache.ks, cache.vs, limits, out),
                      (BF, BF, BF, None, None, I8, I8, FP, FP, torch.int32 if split else None, BF),
                      n, p, live)()
            return out, cache

        q, qs = self.pack_heads(q, rotate=True)
        k, ks = self.pack_heads(k[split:], rotate=True)
        if split:
            # 条件 Query 按可见长度读取 BF16 V，避免旋转混入尚不可见的 Token。
            self.bind(self.lib.dit_attention,
                      (q[:p], cache.k, v[:p], qs[:p], cache.ks, None, None, None, None,
                       layout.limits[:p], out[:p]),
                      (I8, I8, BF, FP, FP, None, None, None, None, torch.int32, BF), p, 0, p)()

        vt, vs = self._rotate_v(v[split:])
        self.bind(self.lib.dit_attention_int8,
                  (q[split:], qs[split:], cache.k, cache.v, cache.ks, cache.vs,
                   k, vt, ks, vs, out[split:]),
                  (I8, FP, I8, I8, FP, FP, I8, I8, FP, FP, BF), p, live)()
        return out, cache

    def euler(self, latents, prediction, sigma, next_sigma):
        if latents.ndim != 2 or latents.shape != prediction.shape or latents.shape[-1] != 64 or not latents.numel():
            raise ValueError("Euler 更新需要等形的 64 通道 latent 和预测值")
        out = torch.empty_like(latents)
        self.bind(self.lib.dit_euler, (latents, prediction, out), (BF, BF, BF),
                  latents.numel(), float(next_sigma - sigma))()
        return out
