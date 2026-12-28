"""按显卡架构选择动态库。优先使用发布库，其次使用本机缓存，最后才调用编译器。"""

import ctypes as ct
from functools import lru_cache

import torch

# 独立算子脚本也从这里导入 CUDA 目录和宿主编译参数。
from .compiler import CUDA, Target, build, host_flags


def initialize():
    """在权重加载前确认当前设备的动态库和导出接口可用。"""
    library(torch.device("cuda:0"))


@lru_cache
def library(device):
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8:
        raise RuntimeError("BF16 Tensor Core 需要 SM80 或更高架构")
    target = Target(major * 10 + minor)

    for path in (target.release, target.local):
        if not target.matches(path):
            continue
        try:
            lib = _load(path, target.fp8)
        except (OSError, AttributeError) as exc:
            print(f"无法使用 {path.name}，将尝试其他构建。{exc}", flush=True)
            continue
        print(f"已加载 CUDA 算子 {path}", flush=True)
        return lib

    print(f"未找到匹配的 {target.arch} 动态库，尝试本地编译。", flush=True)
    return _load(build(target), target.fp8)


def _load(path, fp8):
    """声明 Python 与 CUDA 的调用签名。SM86 不绑定任何 FP8 专用接口。"""
    lib = ct.CDLL(str(path))
    lib.has_fp8 = fp8
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float

    # INT8 量化、投影及融合算子。最后一个参数均为当前 CUDA 流。
    lib.quantize.argtypes = [p, p, p, i, i, p]
    lib.convrot_quantize.argtypes = [p, p, p, i, i, p]
    lib.swiglu_quantize.argtypes = [p, p, p, p, i, i, p]
    lib.norm_quantize.argtypes = [p] * 6 + [i, f, i, p]
    lib.gemm_joined.argtypes = [p] * 11 + [i] * 5 + [p]
    lib.gemm_residual.argtypes = [p] * 6 + [i] * 3 + [p]
    lib.gemm_project.argtypes = [p] * 7 + [i] * 4 + [p]

    # 卷积与 VAE 专用融合算子。
    lib.conv3_int8.argtypes = [p] * 7 + [i] * 11 + [p]
    lib.vae_pack_weight.argtypes = [p] * 3 + [i] * 3 + [p]
    lib.vae_norm.argtypes = [p] * 4 + [i] * 3 + [p]

    # 投影、输入量化和独立的归一化、激活。
    lib.convrot_fp32.argtypes = [p, p, i, i, p]
    lib.quantize_input.argtypes = [p] * 5 + [i] * 3 + [p]
    lib.quantize_qk72.argtypes = [p] * 7 + [i, i, p]
    lib.gemm_bias.argtypes = [p] * 7 + [i] * 4 + [p]
    lib.gemm_bf16.argtypes = [p] * 4 + [i] * 3 + [p]
    lib.layer_norm.argtypes = [p] * 5 + [i, i, f, i, p]
    lib.rms_norm_centered.argtypes = [p, p, p, i, i, f, p]
    for fn in (lib.gelu_bf16, lib.gelu_tanh_bf16, lib.silu_bf16):
        fn.argtypes = [p, p, i, p]

    # DiT 的时间调制、三轴位置、条件缓存与采样。
    lib.dit_time.argtypes = [p, i, f, p]
    lib.dit_modulation.argtypes = [p, p, i, p]
    lib.dit_positions.argtypes = [p] * 3 + [i] * 5 + [p]
    lib.dit_euler.argtypes = [p, p, p, i, f, p]
    lib.dit_pack_heads.argtypes = [p, p, p, i, i, p]
    lib.dit_rotate_v.argtypes = [p, p, p, i, p]
    lib.dit_attention.argtypes = [p] * 11 + [i] * 3 + [p]
    lib.dit_attention_int8.argtypes = [p] * 11 + [i, i, p]

    # 位置编码、注意力及 Qwen 文本输入。
    lib.qk_rope.argtypes = [p] * 8 + [i] * 5 + [f, p]
    lib.attention_bf16.argtypes = [p] * 5 + [i] * 6 + [f, p]
    lib.causal_gqa.argtypes = [p] * 4 + [i] * 4 + [f, p]
    lib.embedding.argtypes = [p, p, p, i, p]

    if fp8:
        lib.attention_int8_fp8.argtypes = [p] * 7 + [i] * 3 + [p]
        lib.vision_split_rope.argtypes = [p] * 6 + [i, p]
        lib.vision_stats.argtypes = [p] * 3 + [i, p]
        lib.vision_transpose_v.argtypes = [p] * 3 + [i, p]
    return lib
