"""单帧 VAE。特征采用 HWC，和 DiT 交换行优先的 BF16 [H/16 × W/16, 64]。"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from compute import ops
from compute.vae.ops import activate, add_up_skip, down_skip, pack_weight, quantize, shortcut, upsample_bf16


CONFIG = Path(__file__).resolve().parents[1] / "compute" / "vae" / "main.json"
DOWN = tuple(tuple(f"encoder.downsamples.{i}.downsamples.{j}" for j in range(3 if i < 4 else 2))
             for i in range(5))
UP = tuple(tuple(f"decoder.upsamples.{i}.upsamples.{j}" for j in range(4 if i < 4 else 3))
           for i in range(5))
INT8_BLOCKS = tuple(name for i in (0, 1, 3, 4) for name in UP[i][:3])

# 只有跨条带复用的组需要阶段性驻留，其余权重逐层预取。
ENC_TILES = ("encoder.conv1", *DOWN[0], *DOWN[1])
DEC_TILES = (UP[1][3], *UP[2], *UP[3], *UP[4], "decoder.head")


def packing_plan(layers):
    """仅处理解码器指定残差块的两个 3×3 卷积，前向也使用同一份块列表。"""
    for name in INT8_BLOCKS:
        yield name, ("residual.2", "residual.6"), pack_weight


# ---------- 基础计算块 ----------

def conv(x, weights, name, **options):
    return ops.conv3x3_bf16(x, weights[name + ".weight"], weights[name + ".bias"], **options)


def linear(x, weights, name):
    weight = weights[name + ".weight"].flatten(1)
    bias = weights[name + ".bias"]
    if weight.shape[0] % 128 == 0:
        y = ops.bf16_linear(x.flatten(0, 1), weight, bias)
        return y.view(*x.shape[:2], -1)
    if name.endswith(".shortcut"):
        return shortcut(x, weight, bias)
    return F.linear(x, weight, bias)


def residual(x, weights, name, scales=None):
    """两次归一化和卷积。量化层把第二次卷积的残差加法融合到写回。"""
    projected = name + ".shortcut.weight" in weights
    skip = linear(x, weights, name + ".shortcut") if projected else x
    if name not in INT8_BLOCKS:
        for a, c in ((0, 2), (3, 6)):
            gamma = weights[f"{name}.residual.{a}.gamma"]
            x = conv(activate(x, gamma), weights, f"{name}.residual.{c}")
        return x.add_(skip)

    # 每级首块的原输入还要用于跨级捷径，后两块可原地覆盖自身残差。
    state = None if not projected and name.endswith(".0") else skip
    for a, c in ((0, 2), (3, 6)):
        key = f"{name}.residual.{a}.gamma"
        scale = None if scales is None else scales[key]
        q, xs = quantize(x, weights[key], scale)
        p = f"{name}.residual.{c}"
        x = ops.conv3x3_int8(q, weights[p + ".weight"], xs, weights[p + ".weight_scale"],
                             weights[p + ".bias"], residual=skip if c == 6 else None,
                             out=state if c == 6 else None)
        del q
    return x


def attend(x, weights, name):
    """单头全注意力。只分段提交 Q，所有查询仍访问完整的 K/V。"""
    c = x.shape[-1]
    gamma = weights[name + ".norm.gamma"].flatten()
    norm = F.normalize(x.float(), dim=-1).bfloat16() * math.sqrt(c) * gamma
    qkv = linear(norm, weights, name + ".to_qkv").view(-1, 3, c)
    q, k, v = (t.contiguous() for t in qkv.split(1, dim=1))
    del norm, qkv
    out = torch.empty_like(q)
    for start in range(0, len(q), 1024):
        part = slice(start, start + 1024)
        out[part].copy_(ops.attention(q[part], k, v))
    return x + linear(out.view_as(x), weights, name + ".proj")


def head(x, weights, name):
    return conv(activate(x, weights[name + ".0.gamma"]), weights, name + ".2")


def downsample(x, weights, name):
    return conv(x, weights, name + ".resample.1", stride=2, padding=(0, 1, 0, 1))


def upsample(x, weights, name):
    p = name + ".resample.1"
    return upsample_bf16(x, weights[p + ".weight"], weights[p + ".bias"])


# 整图阶段按 (权重组, 计算函数) 排列，供 Pipeline 调度。
def _middle(model):
    return tuple((f"{model}.middle.{i}", fn) for i, fn in enumerate((residual, attend, residual)))


ENC_STAGES = tuple(tuple((name, downsample if i == 2 else residual)
                         for i, name in enumerate(names)) for names in DOWN)
ENC_OUT = (*_middle("encoder"), ("encoder.head", head), ("conv1", linear))
DEC_IN = (("conv2", linear), ("decoder.conv1", conv), *_middle("decoder"))
DEC_STAGES = tuple(tuple((name, residual) for name in names[:3]) for names in UP)
DEC_FIRST = (*DEC_STAGES[0], (UP[0][3], upsample))


class VAE:
    """常量保留在 CPU，各阶段按需上传。模型权重由 Pipeline 在计算时传入。"""

    def __init__(self, model_dir: Path, device):
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if (cfg["z_dim"] != 64 or not cfg["is_residual"] or
                cfg["temperal_downsample"] != [False, True, True, True]):
            raise ValueError("仅适配本项目的单帧 Qwen-Image 2.1 VAE")
        self.device = torch.device(device)
        self.mean_std = torch.tensor([cfg["latents_mean"], cfg["latents_std"]], dtype=ops.FP,
                                     device="cpu")

        params = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.encode_rows = params["encode_rows"]
        self.decode_rows = params["decode_rows"]
        if (self.encode_rows <= 0 or self.encode_rows % 4 or
                self.decode_rows <= 0 or self.decode_rows % 8):
            raise ValueError("VAE 编码、解码条带高度须分别是 4 和 8 的正倍数")
        scales = params["scales"]
        keys = {f"{name}.residual.{a}.gamma" for level in (3, 4)
                for name in UP[level][:3] for a in (0, 3)}
        if keys != scales.keys() or any(not math.isfinite(v) or v <= 0 for v in scales.values()):
            raise ValueError("VAE 末两级需要 12 个有效的固定量化系数")
        self.scale_keys = tuple(scales)
        self.scale_values = torch.tensor(list(scales.values()), dtype=ops.FP, device="cpu")

    # ---------- 编解码主流程 ----------

    def encode(self, image, run_chain, tiles):
        """Pipeline 提供逐层调度函数和条带权重上下文，VAE 负责级间残差。"""
        with tiles as weights:
            x = self.encode_tiles(image, weights)

        for level in (2, 3, 4):
            skip = down_skip(x, level)
            x = run_chain(x, ENC_STAGES[level]).add_(skip)
            del skip
        return self.to_latent(run_chain(x, ENC_OUT))

    def decode(self, latent, size, run_chain, tiles):
        """先处理低分辨率特征，再让所有高分辨率条带共用一批权重。"""
        x = run_chain(self.from_latent(latent, size), DEC_IN)
        x = add_up_skip(run_chain(x, DEC_FIRST), x, 0)
        base = run_chain(x, DEC_STAGES[1])
        with tiles as weights:
            rgba = self.decode_tiles(x, base, size, weights)
        return to_image(rgba)

    # ---------- 条带编码与 latent 转换 ----------

    def encode_tiles(self, image: Image.Image, weights):
        """输入为与视觉网格对齐的 RGBA。前两级按条带执行，输出降采样四倍。"""
        w, h = image.size
        if image.mode != "RGBA" or w % 16 or h % 16:
            raise ValueError("VAE 参考图需要 RGBA，宽高须为 16 的倍数")
        data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        x = data.view(h, w, 4).to(self.device).float().div_(127.5).sub_(1).bfloat16()
        rows = self.encode_rows
        low = x.new_empty(h // 4, w // 4, 192)
        for y in range(0, h, rows):
            end = min(h, y + rows)
            # 上下各 16 行覆盖输入卷积、残差块和两次降采样。
            a, b = max(y - 16, 0), min(h, end + 16)
            if b == h:
                a = min(a, max(0, h - min(rows, 192)))
            strip = conv(x[a:b], weights, "encoder.conv1")
            for level in (0, 1):
                skip = down_skip(strip, level)
                for name, fn in ENC_STAGES[level]:
                    strip = fn(strip, weights, name)
                strip.add_(skip)
                del skip
            low[y // 4:end // 4].copy_(strip[(y - a) // 4:(end - a) // 4])
        return low

    def to_latent(self, posterior):
        """使用后验均值，参考图编码无需采样。"""
        mu = posterior[..., :64]
        mean, std = self.mean_std.to(self.device, non_blocking=True).unbind()
        return ((mu.float() - mean) / std).bfloat16().reshape(-1, 64).contiguous()

    def from_latent(self, latent, size):
        w, h = size
        if (min(w, h) <= 0 or w % 16 or h % 16 or latent.shape != (h * w // 256, 64)
                or latent.device != self.device or latent.dtype != ops.BF):
            raise ValueError("VAE 输入 latent 的尺寸、设备或精度错误")
        mean, std = self.mean_std.to(self.device, non_blocking=True).unbind()
        return (latent.float() * std + mean).bfloat16().view(h // 16, w // 16, 64)

    # ---------- 条带解码 ----------

    @staticmethod
    def _blocks(x, weights, level, scales):
        for name, fn in DEC_STAGES[level]:
            x = fn(x, weights, name, scales if level >= 3 else None)
        return x

    def decode_tiles(self, x, base, size, weights):
        """第二次放大起跨级执行条带。依次裁掉重叠边界，只回写有效 RGBA 行。"""
        w, h = size
        # 一次上传全部固定系数，所有条带共享，函数返回后释放。
        values = self.scale_values.to(self.device, non_blocking=True)
        scales = dict(zip(self.scale_keys, values.split(1), strict=True))
        rgba = x.new_empty(h, w, 4)
        for start in range(0, h, self.decode_rows):
            end = min(start + self.decode_rows, h)
            a, b = max(0, start // 8 - 7), min(h // 8, end // 8 + 7)
            tile = add_up_skip(upsample(base[a:b], weights, UP[1][3]), x[a:b], 1)
            a *= 2
            for level, factor, halo in ((2, 4, 6), (3, 2, 4)):
                branch = self._blocks(tile, weights, level, scales)
                lo = max(0, start // factor - halo)
                hi = min(h // factor, end // factor + halo)
                region = slice(lo - a, hi - a)
                up = upsample(branch[region], weights, UP[level][3])
                tile = add_up_skip(up, tile[region], level)
                del branch, up
                a = 2 * lo
            tile = self._blocks(tile, weights, 4, scales)
            y = head(tile, weights, "decoder.head")
            rgba[start:end].copy_(y[start - a:end - a])
            del tile, y
        return rgba


def to_image(rgba):
    if not torch.isfinite(rgba).all():
        raise ValueError("VAE 解码结果含非有限值")
    pixels = rgba.float().clamp_(-1, 1).add_(1).mul_(127.5).round_().byte()
    return Image.fromarray(pixels.cpu().numpy())
