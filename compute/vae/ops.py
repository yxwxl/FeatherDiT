"""单帧 VAE 的融合量化、通道投影和空间采样。"""

import torch
import torch.nn.functional as F

from ..ops import FP, I8, _check, _launch, conv3x3_bf16


def pack_weight(weight):
    """启动时执行一次。按 OHWI 排列，每个输出通道独立旋转量化。"""
    _check(weight)
    if weight.ndim == 5:
        weight = weight.squeeze(2)
    co, ci, kh, kw = weight.shape
    if (kh, kw) != (3, 3) or ci < 64 or ci % 16 or co % 16:
        raise ValueError("VAE INT8 权重需要通道按 16 对齐的单帧 3×3 卷积")
    w = weight.permute(0, 2, 3, 1).contiguous().view(co, -1)
    width = w.shape[1]
    pitch = (width + 63) // 64 * 64
    q = w.new_empty((co, pitch), dtype=I8)
    scales = w.new_empty(co, dtype=FP)
    _launch(w, "vae_pack_weight", w, q, scales, co, width // 16, pitch // 16)
    return q, scales


def _norm(x, gamma, out, scale):
    _check(x)
    _check(gamma, like=x)
    h, w, c = x.shape
    if gamma.numel() != c or x.data_ptr() % 16 or gamma.data_ptr() % 16:
        raise ValueError("归一化需要每通道一个 gamma，输入和 gamma 须按 16 字节对齐")
    # 和 vae.cu 中的 Peak、Pack、Activate 对应。
    mode = 0 if out is None else 1 if scale is not None else 2
    _launch(x, "vae_norm", x, gamma, out, scale, h * w, c, mode)


def activate(x, gamma):
    out = torch.empty_like(x)
    _norm(x, gamma, out, None)
    return out


def quantize(x, gamma, scale=None):
    """融合 RMSNorm、SiLU、H16 和 INT8 量化。固定系数省去全图峰值扫描。"""
    if scale is None:
        scale = x.new_zeros(1, dtype=FP)
        _norm(x, gamma, None, scale)
    else:
        _check(scale, like=x, dtype=FP)
        if scale.shape != (1,):
            raise ValueError("固定量化需要一个缩放系数")
    q = torch.empty_like(x, dtype=I8)
    _norm(x, gamma, q, scale)
    return q, scale


def shortcut(x, weight, bias):
    # 固定 GEMM 行数，避免 cuBLAS 因末条高度变化而改变 BF16 累加顺序。
    out = x.new_empty(*x.shape[:2], weight.shape[0])
    rows = 16384
    dst = out.flatten(0, 1)
    for i, part in enumerate(x.flatten(0, 1).split(rows)):
        n = len(part)
        if n < rows:
            part = F.pad(part, (0, 0, 0, rows - n))
        dst[i * rows:i * rows + n].copy_(F.linear(part, weight, bias)[:n])
    return out


def down_skip(x, level):
    """单帧的时间补零与 2×2 平均池化，按原通道顺序合并。"""
    if level == 4:
        return x
    avg = F.avg_pool2d(x.permute(2, 0, 1), 2).permute(1, 2, 0)
    if level == 0:
        return avg
    # 时间轴左侧补一空帧，每个输入通道依次对应零和空间平均值。
    out = x.new_zeros(avg.shape[0], avg.shape[1], avg.shape[2] * 2)
    out[..., 1::2] = avg
    return out


def add_up_skip(y, src, level):
    """单帧 DupUp3D。直接在放大后的特征图上相加，避免构造同尺寸捷径副本。"""
    h, w, _ = src.shape
    dst = y.view(h, 2, w, 2, -1)
    if level < 2:
        dst.add_(src[:, None, :, None, :])
    elif level == 2:
        dst.add_(src[:, None, :, None, 1::2])
    else:
        for row in (0, 1):
            dst[:, row].add_(src[:, :, None, row::2])
    return y


def upsample_bf16(x, weight, bias):
    """每批固定 32 行，避免整图放大副本，也避免不同条带触发不同的卷积算法。"""
    rows = 32
    h, w, c = x.shape
    out = x.new_empty(2 * h, 2 * w, c)
    for y in range(0, h, rows):
        a, b = max(y - 1, 0), min(h, y + rows + 1)
        part = x[a:b]
        top, bottom = a - y + 1, y + rows + 1 - b
        if top or bottom:
            part = F.pad(part, (0, 0, 0, 0, top, bottom))
        z = conv3x3_bf16(part, weight, bias, upsample=True)
        length = min(rows, h - y) * 2
        out[2 * y:2 * y + length].copy_(z[2:2 + length])
    return out
