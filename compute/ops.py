"""通用 CUDA 算子。量化和矩阵乘法可提前绑定显存，注意力及位置编码直接返回张量。"""

import torch
import torch.nn.functional as F

from .build import library


BF, I8, FP = torch.bfloat16, torch.int8, torch.float32


def check_quant(q, xs, m, k):
    if m <= 0 or q.shape != (m, k) or xs.shape != (m, 1):
        raise ValueError("量化输出需要 Q[M,K] 和 Scale[M,1]")


def check_projection(q, xs, w, ws, out):
    m, k = q.shape
    n, wk = w.shape
    if min(m, n, k) <= 0 or k != wk or out.shape != (m, n):
        raise ValueError("投影需要 Q[M,K]、W[N,K] 和 Out[M,N]")
    if xs.shape != (m, 1) or ws.shape != (n, 1):
        raise ValueError("投影缩放系数应为 [M,1]、[N,1]")
    if q.data_ptr() % 16 or w.data_ptr() % 16 or out.data_ptr() % 4:
        raise ValueError("INT8 矩阵需要 16 字节对齐，BF16 输出需要 4 字节对齐")


class FusionOps:
    def __init__(self):
        self.lib = library(torch.device("cuda", torch.cuda.current_device()))

    @staticmethod
    def bind(func, tensors, dtypes, *dims):
        """检查张量布局并固定地址，执行时使用 PyTorch 当前流。"""
        device = torch.cuda.current_device()
        for t, dtype in zip(tensors, dtypes):
            if t is None and dtype is None:
                continue
            if t is None or not t.is_cuda or t.device.index != device or not t.is_contiguous() or t.dtype != dtype:
                raise ValueError(f"{func.__name__} 需要当前 GPU 上连续的 {dtype} 张量")
        args = [None if t is None else t.data_ptr() for t in tensors] + list(dims)

        def launch():
            status = func(*args, torch.cuda.current_stream().cuda_stream)
            if status:
                raise RuntimeError(f"{func.__name__} 启动失败，CUDA 错误码 {status}")

        launch.tensors = tensors  # 保持各指针对应的存储有效
        return launch

    def quantize(self, rotated, q, xs):
        m, k = rotated.shape
        if q.shape != rotated.shape or xs.shape != (m, 1):
            raise ValueError("逐行量化需要 Q[M,K] 和 Scale[M,1]")
        types = (torch.float32, torch.int8, torch.float32)
        return self.bind(self.lib.quantize, (rotated, q, xs), types, m, k)

    def convrot_quantize(self, x, q, xs):
        """直接绑定 BF16 激活、INT8 输出和逐行 FP32 缩放系数。"""
        m, k = x.shape
        if m <= 0 or k not in (4096, 12288) or q.shape != x.shape or xs.shape != (m, 1):
            raise ValueError("融合算子需要 X/Q[M,K] 和 Scale[M,1]，K 为 4096 或 12288")
        if x.data_ptr() % 16 or q.data_ptr() % 8:
            raise ValueError("融合算子需要 X 按 16 字节对齐、Q 按 8 字节对齐")
        types = (torch.bfloat16, torch.int8, torch.float32)
        return self.bind(self.lib.convrot_quantize, (x, q, xs), types, m, k)

    def quantize_rows(self, x):
        """复用已有 ConvRot。64/256 维辅助投影走通用旋转，主干走融合量化。"""
        m, k = x.shape
        if x.dtype != BF or m <= 0 or k not in (64, 256, 4096, 12288):
            raise ValueError("需要 BF16 矩阵，K 为 64、256、4096 或 12288")
        q = x.new_empty((m, k), dtype=I8)
        scales = x.new_empty((m, 1), dtype=FP)
        if k in (4096, 12288):
            self.convrot_quantize(x, q, scales)()
        else:
            src = x.float()
            rotated = torch.empty_like(src)
            self.bind(self.lib.convrot_fp32, (src, rotated), (FP, FP), m, k)()
            self.quantize(rotated, q, scales)()
        return q, scales

    def linear(self, x, weight):
        """辅助层接受原始 BF16 权重或预先 quantize_rows 得到的 INT8 权重对。"""
        if isinstance(weight, tuple):
            return self.project(self.quantize_rows(x), weight)
        return bf16_linear(x, weight)

    def project(self, left, right, *, skip=None, gate=None, prefix=0, inplace=False):
        """INT8 无偏置投影，可在写回时计算 skip + gate * y。"""
        x, xs = left
        w, ws = right
        m, k = x.shape
        n = w.shape[0]
        gated = gate is not None
        if gated != (skip is not None) or not 0 <= prefix <= m or (inplace and not gated):
            raise ValueError("门控和残差需成对提供，仅残差允许原地更新")
        if (n != 64 and n % 128) or k % 64 or (gated and n % 128):
            raise ValueError("投影要求 K 对齐 64、N 对齐 128，无门控时也允许 N=64")
        if gated and (skip.shape != (m, n) or gate.shape != (2 if prefix else 1, n)
                      or skip.data_ptr() % 4 or gate.data_ptr() % 4):
            raise ValueError("门控投影需要等形残差和按目标、条件排列的门值")
        out = skip if inplace else x.new_empty((m, n), dtype=BF)
        check_projection(x, xs, w, ws, out)
        extra = BF if gated else None
        self.bind(self.lib.gemm_project, (x, w, xs, ws, skip, gate, out),
                  (I8, I8, FP, FP, extra, extra, BF), m, n, k, prefix)()
        return out

    def rms_quantize(self, x, weight, q, xs, residual=None, summed=None, eps=1e-6):
        m, k = x.shape
        check_quant(q, xs, m, 4096)
        if k != 4096 or weight.shape != (k,):
            raise ValueError("RMSNorm 需要 4096 维权重")
        add = residual is not None
        if add != (summed is not None) or add and (residual.shape != x.shape or summed.shape != x.shape):
            raise ValueError("残差输入和求和输出需成对提供，且与输入等形")
        extra = BF if add else None
        return self.bind(self.lib.norm_quantize, (x, weight, residual, summed, q, xs),
                         (BF, BF, extra, extra, I8, FP), m, eps, 0)

    def layer_quantize(self, x, scale, q, xs, eps=1e-6):
        """DiT 使用 LayerNorm(x) * (1 + scale)，支持通道广播和逐元素调制。"""
        m, k = x.shape
        check_quant(q, xs, m, 4096)
        if k != 4096 or scale.shape not in ((k,), (1, k), x.shape):
            raise ValueError("DiT 调制量需要 [4096]、[1,4096] 或 [M,4096]")
        return self.bind(self.lib.norm_quantize, (x, scale, None, None, q, xs),
                         (BF, BF, None, None, I8, FP), m, eps, 1 if scale.numel() == k else 2)

    def swiglu_quantize(self, gate, up, q, xs, threads=512):
        m, k = gate.shape
        check_quant(q, xs, m, 12288)
        if up is None:
            if k != 24576:
                raise ValueError("合并输入需要 [M,24576]")
        elif up.shape != gate.shape or k != 12288:
            raise ValueError("独立的 gate 和 up 都需要 [M,12288]")
        return self.bind(self.lib.swiglu_quantize, (gate, up, q, xs),
                         (BF, None if up is None else BF, I8, FP), m, threads)

    def gemm_joined(self, q, xs, projections):
        """一次提交 2 或 3 个共用输入的投影，各项为 (W, W_scale, Out)。"""
        if len(projections) not in (2, 3):
            raise ValueError("仅支持两个或三个投影")
        tensors, types, widths = [q, xs], [I8, FP], []
        for w, ws, out in projections:
            check_projection(q, xs, w, ws, out)
            tensors.extend((w, ws, out))
            types.extend((I8, FP, BF))
            widths.append(w.shape[0])
        if len(widths) == 2:
            tensors.extend([None] * 3)
            types.extend([None] * 3)
            widths.append(0)
        return self.bind(self.lib.gemm_joined, tensors, types, *q.shape, *widths)

    def gemm_residual(self, q, w, xs, ws, residual, out):
        check_projection(q, xs, w, ws, out)
        if residual.shape != out.shape or residual.data_ptr() % 4:
            raise ValueError("残差应与投影输出等形且按 4 字节对齐")
        return self.bind(self.lib.gemm_residual, (q, w, xs, ws, residual, out),
                         (I8, I8, FP, FP, BF, BF), q.shape[0], *w.shape)


# ---------- 即时调用的张量检查和当前流启动 ----------

def _check(x, *, like=None, dtype=torch.bfloat16):
    if not x.is_cuda or x.dtype != dtype or not x.is_contiguous() or not x.ndim or not x.numel():
        raise ValueError(f"需要连续、非空的 CUDA {dtype} 张量")
    if like is not None and x.device != like.device:
        raise ValueError("所有输入须在同一 GPU")


def _param(x, value, width, *, broadcast=False):
    """检查通道向量，或允许与输入等形的逐元素调制参数。"""
    if value is None:
        return
    _check(value, like=x)
    if value.numel() != width and not (broadcast and value.shape == x.shape):
        raise ValueError(f"通道参数长度应为 {width}" + (" 或与输入等形" if broadcast else ""))


def _launch(x, name, *args):
    with torch.cuda.device(x.device):
        fn = getattr(library(x.device), name)
        stream = torch.cuda.current_stream()
        params = [a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args]
        status = fn(*params, stream.cuda_stream)
        if status:
            raise RuntimeError(f"{name} 启动失败，CUDA 错误码 {status}")


# ---------- 单帧 HWC 卷积 ----------

def conv3x3_bf16(x, weight, bias, *, stride=1, padding=1, upsample=False):
    """支持单帧 3D 权重、最近邻放大和降采样时的非对称补边。"""
    if weight.ndim == 5:
        weight = weight.squeeze(2)
    data = x.permute(2, 0, 1).unsqueeze(0)
    if upsample:
        data = F.interpolate(data, scale_factor=2, mode="nearest")
    if isinstance(padding, tuple) and len(padding) == 4:
        data = F.pad(data, padding)
        padding = 0
    y = F.conv2d(data, weight, bias, stride=stride, padding=padding)
    return y.squeeze(0).permute(1, 2, 0).contiguous()


def conv3x3_int8(x, weight, xs, ws, bias, *, residual=None, out=None):
    """同尺寸卷积，INT32 累加后融合反量化、偏置和可选残差。"""
    _check(x, dtype=I8)
    _check(weight, like=x, dtype=I8)
    _check(xs, like=x, dtype=FP)
    _check(ws, like=x, dtype=FP)
    h, w, ci = x.shape
    co, pitch = weight.shape
    if (ci < 64 or ci % 16 or co % 16 or pitch != (9 * ci + 63) // 64 * 64
            or x.data_ptr() % 16 or weight.data_ptr() % 16):
        raise ValueError("INT8 卷积通道或权重对齐不正确")
    if xs.shape != (1,) or ws.shape != (co,):
        raise ValueError("卷积需要每张图和每个输出通道各一个缩放系数")
    _param(x, bias, co)
    shape = (h, w, co)
    if out is None:
        out = x.new_empty(shape, dtype=BF)
    for value in (residual, out):
        if value is not None:
            _check(value, like=x)
            if value.shape != shape or value.data_ptr() % 4:
                raise ValueError("卷积残差和输出须等形且按 4 字节对齐")
    _launch(x, "conv3_int8", x, weight, xs, ws, bias, residual, out,
            1, h, w, ci, co, h, w, 1, 1, 1, 0)
    return out


# ---------- 归一化、激活与投影 ----------

def layer_norm(x, weight=None, bias=None, *, scale=None, eps=1e-6):
    """最后一维做 LayerNorm，可选仿射参数和 DiT 的 (1 + scale) 调制。"""
    _check(x)
    width = x.shape[-1]
    if eps <= 0:
        raise ValueError("eps 必须为正")
    _param(x, weight, width)
    _param(x, bias, width)
    _param(x, scale, width, broadcast=True)
    out = torch.empty_like(x)
    shared = scale is not None and scale.numel() == width
    _launch(x, "layer_norm", x, weight, bias, scale, out, x.numel() // width,
            width, eps, shared)
    return out


def rms_norm_centered(x, weight, eps=1e-6):
    """RMSNorm 使用 1 + weight 作为通道增益。"""
    _check(x)
    width = x.shape[-1]
    if weight is None or eps <= 0:
        raise ValueError("RMSNorm 需要权重和正的 eps")
    _param(x, weight, width)
    out = torch.empty_like(x)
    _launch(x, "rms_norm_centered", x, weight, out, x.numel() // width, width, eps)
    return out


def _activate(name, x):
    _check(x)
    out = torch.empty_like(x)
    _launch(x, name, x, out, x.numel())
    return out


def gelu(x, *, approximate=False):
    return _activate("gelu_tanh_bf16" if approximate else "gelu_bf16", x)


def silu(x):
    return _activate("silu_bf16", x)


def bf16_linear(x, weight, bias=None):
    """BF16 投影，FP32 累加后可选加偏置。"""
    _check(x)
    _check(weight, like=x)
    m, k = x.shape
    n, wk = weight.shape
    if bias is not None:
        _check(bias, like=x)
        if bias.shape != (n,) or bias.data_ptr() % 4:
            raise ValueError("偏置需要 [N] 且按 4 字节对齐")
    if (wk != k or (n % 128 and (bias is not None or n != 64)) or k % 32
            or x.data_ptr() % 16 or weight.data_ptr() % 16):
        raise ValueError("BF16 投影要求 K 对齐 32、N 对齐 128，无偏置时也允许 N=64")
    out = x.new_empty((m, n))
    _launch(x, "gemm_bf16", x, weight, bias, out, m, n, k)
    return out


def pack_weight(weight):
    """将一块 BF16 投影权重转换为 (INT8, FP32 Scale)，供 fused_project 重用。"""
    _check(weight)
    n, k = weight.shape
    if k not in (1152, 4304):
        raise ValueError("投影权重输入宽度应为 1152 或 4304")
    # 必须先按真实 K 旋转，补零会改变末尾分组。原权重保持不变。
    src = weight.float()
    w = torch.empty_like(src)
    _launch(src, "convrot_fp32", src, w, n, k)
    if n % 128 or k % 32:
        w = torch.nn.functional.pad(w, (0, -k % 32, 0, -n % 128))
    scale = w.abs().amax(-1, keepdim=True).clamp_min_(1e-20).div_(127)
    return w.div_(scale).clamp_(-127, 127).round_().to(I8), scale


def fused_input(x, weight=None, bias=None, *, gelu=False):
    """可选 LayerNorm 或 GELU，随后按组 ConvRot、逐行量化。"""
    _check(x)
    m, k = x.shape
    norm = weight is not None
    if (norm != (bias is not None) or (norm and gelu) or k != (4304 if gelu else 1152)
            or (norm and (weight.shape != (k,) or bias.shape != (k,))) or x.data_ptr() % 16):
        raise ValueError("LayerNorm 和直接输入需要 1152 维，GELU 需要 4304 维，输入须按 16 字节对齐")
    _param(x, weight, k)
    _param(x, bias, k)
    q = x.new_empty((m, k + (-k % 32)), dtype=I8)
    scale = x.new_empty((m, 1), dtype=FP)
    mode = 2 if gelu else int(norm)
    _launch(x, "quantize_input", x, weight, bias, q, scale, m, k, mode)
    return q, scale


def fused_project(left, right, bias, residual=None):
    """INT8 投影写回时加偏置和可选残差，按 bias 长度裁掉填充列。"""
    x, xs = left
    w, ws = right
    _check(x, dtype=I8)
    _check(w, like=x, dtype=I8)
    _check(xs, like=x, dtype=FP)
    _check(ws, like=x, dtype=FP)
    _check(bias, like=x)
    if residual is not None:
        _check(residual, like=x)
    m, k = x.shape
    n, wk = w.shape
    width = bias.numel()
    if (k not in (1152, 4320) or wk != k or xs.shape != (m, 1) or ws.shape != (n, 1)
            or (width + 127) // 128 * 128 != n or width % 2 or bias.shape != (width,)
            or x.data_ptr() % 16 or w.data_ptr() % 16 or bias.data_ptr() % 4
            or (residual is not None and (residual.shape != (m, width) or residual.data_ptr() % 4))):
        raise ValueError("融合投影的矩阵、偏置、残差形状或地址不匹配")
    out = x.new_empty((m, width), dtype=BF)
    _launch(x, "gemm_bias", x, w, xs, ws, bias, residual, out, m, n, k, width)
    return out


# ---------- 位置编码和注意力 ----------

def _heads(q, k):
    _check(q)
    _check(k, like=q)
    if q.ndim != 3 or k.ndim != 3 or q.shape[2] != k.shape[2] or q.shape[1] % k.shape[1]:
        raise ValueError("需要 [tokens, heads, dim]，Q 与 K 头维相同，Q 头数为 K 头数的整数倍")


def qk_rope(q, k, cos, sin, *, q_weight=None, k_weight=None, adjacent=False, eps=1e-6):
    """模型提供已按各轴排好的 FP32 cos/sin 表。DiT 使用 adjacent=True。"""
    _heads(q, k)
    tokens, hq, dim = q.shape
    if k.shape[0] != tokens or (q_weight is None) != (k_weight is None) or eps <= 0:
        raise ValueError("Q/K 序列长度须相同，QK Norm 权重须成对提供，eps 须为正")
    if dim != 128 and not (dim == 72 and not adjacent and q_weight is None):
        raise ValueError("支持 128 维文本或 DiT 头，以及 72 维视觉头")
    for table in (cos, sin):
        _check(table, like=q, dtype=torch.float32)
        if table.shape != (tokens, dim // 2):
            raise ValueError("RoPE 角度表应为 [tokens, dim/2]")
    _param(q, q_weight, dim)
    _param(k, k_weight, dim)
    qo, ko = torch.empty_like(q), torch.empty_like(k)
    _launch(q, "qk_rope", q, k, q_weight, k_weight, cos, sin, qo, ko,
            tokens, hq, k.shape[1], dim, adjacent, eps)
    return qo, ko


def attention(q, k, v, *, causal=False, limits=None, scale=None):
    """单序列 BF16 注意力。causal 右对齐，limits[i] 指第 i 行可见的 KV 前缀长度。"""
    _heads(q, k)
    _check(v, like=q)
    nq, hq, dim = q.shape
    nk, hk, _ = k.shape
    if k.shape != v.shape or dim not in (72, 128, 768, 1152):
        raise ValueError("K/V 须等形，支持的头维为 72、128、768、1152")
    if causal and (nq > nk or limits is not None):
        raise ValueError("因果模式需要 Q 长度不超过 KV 长度，且不能同时提供 limits")
    if limits is not None:
        _check(limits, like=q, dtype=torch.int32)
        if limits.shape != (nq,):
            raise ValueError("limits 应为每个查询提供一个前缀长度")
    # 宽头路径按 16 字节异步加载。连续切片仍可能带有非对齐的 storage_offset。
    if dim in (768, 1152) and (q.data_ptr() | k.data_ptr() | v.data_ptr()) % 16:
        q, k, v = (x.clone() if x.data_ptr() % 16 else x for x in (q, k, v))
    out = torch.empty_like(q)
    # 等长文本预填充。非整块、KV cache 和自定义掩码保留通用路径。
    if (causal and nq == nk and dim == 128 and nq % 32 == 0
            and not (k.data_ptr() % 16 or v.data_ptr() % 16)):
        warps = 4 if nq % 64 == 0 and nq >= 512 else 2
        _launch(q, "causal_gqa", q, k, v, out, nq, hq, hk, warps,
                dim ** -0.5 if scale is None else scale)
        return out
    _launch(q, "attention_bf16", q, k, v, out, limits, nq, nk, hq, hk, dim,
            causal, dim ** -0.5 if scale is None else scale)
    return out


# ---------- INT8 QK + FP8 PV，按单张图像的实际 token 数处理 ----------

def fp8_dtype(device):
    if torch.cuda.get_device_capability(device) < (8, 9):
        raise RuntimeError("FP8 Attention 需要 SM89 或更高架构")
    return torch.float8_e4m3fn


def quantize_qk(q, k, mean):
    """Q/K 按 64+8 分组旋转。K 读取时减去每个通道的均值。"""
    _check(q)
    _check(k, like=q)
    _check(mean, like=q, dtype=FP)
    heads, n, d = q.shape
    if (d != 72 or k.shape != q.shape or mean.shape != (heads, d, 1)
            or q.data_ptr() % 16 or k.data_ptr() % 16):
        raise ValueError("需要 16 字节对齐的 Q/K[heads,tokens,72] 和均值 [heads,72,1]")
    nq, nk = n + (-n % 16), n + (-n % 64)
    qo = q.new_empty((heads, nq, d), dtype=I8)
    ko = q.new_empty((heads, nk, d), dtype=I8)
    qs = q.new_empty((heads, nq, 1), dtype=FP)
    ks = q.new_empty((heads, nk, 1), dtype=FP)
    _launch(q, "quantize_qk72", q, k, mean, qo, ko, qs, ks, heads, n)
    return (qo, qs), (ko, ks)


def fused_attention(queries, keys, values, out, warps=4):
    """在线 Softmax，输出为 BF16 [heads,tokens,72]，由 out 指定有效长度。"""
    q, qs = queries
    k, ks = keys
    vt, vs = values
    _check(out)
    _check(q, like=out, dtype=I8)
    _check(k, like=out, dtype=I8)
    _check(vt, like=out, dtype=fp8_dtype(out.device))
    for scale in (qs, ks, vs):
        _check(scale, like=out, dtype=FP)
    heads, n, d = out.shape
    nq, nk, nv = (n + (-n % align) for align in (16, 64, 32))
    if (warps not in (4, 8) or d != 72 or q.shape != (heads, nq, d) or k.shape != (heads, nk, d)
            or vt.shape != (heads, d, nv) or qs.shape != (heads, nq, 1)
            or ks.shape != (heads, nk, 1) or vs.shape != (heads, d, 1)
            or vt.data_ptr() % 16 or ks.data_ptr() % 16 or k.data_ptr() % 8
            or q.data_ptr() % 4 or out.data_ptr() % 4):
        raise ValueError("混合精度 Attention 需要 4 或 8 个 warp，Q/K/V 分别按 16/64/32 行补齐")
    _launch(out, "attention_int8_fp8", q, k, vt, qs, ks, vs, out, heads, n, warps)
    return out
