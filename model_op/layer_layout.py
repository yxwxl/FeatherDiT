"""只读 Safetensors 文件头，规划每个权重组的连续内存布局。"""

import json
import math
import mmap
from dataclasses import dataclass, field


TENSOR_ALIGNMENT = 256
PAGE_SIZE = mmap.PAGESIZE
DTYPE_BYTES = {"BF16": 2, "F32": 4, "I8": 1, "U8": 1}


def align_up(size: int, alignment: int) -> int:
    return (size + alignment - 1) // alignment * alignment


def layer_name(model: str, key: str) -> str:
    """保留原始模块前缀，量化参数随对应权重分组。"""
    parts = key.split(".")
    if model == "dit":
        depth = 2 if parts[0] == "transformer_blocks" else 1
    elif model == "qwen-vl":
        if key.startswith(("model.visual.blocks.", "model.visual.deepstack_merger_list.")):
            depth = 4
        elif key.startswith(("model.visual.", "model.layers.")):
            depth = 3
        else:
            depth = 2 if parts[0] == "model" else 1
    elif model == "vae":
        if parts[0] in ("conv1", "conv2"):
            depth = 1
        elif parts[1] in ("downsamples", "upsamples"):
            # 单帧只调度空间卷积。时间卷积单独保留在 CPU，避免随重采样上传。
            depth = 6 if len(parts) > 5 and parts[5] == "time_conv" else 5
        else:
            depth = 3 if parts[1] == "middle" else 2
    else:
        raise ValueError(f"未配置分层规则的模型：{model}")
    return ".".join(parts[:depth])


@dataclass(frozen=True)
class TensorLayout:
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    file_offset: int   # 相对文件起点
    offset: int        # 相对本组内存起点


@dataclass
class LayerLayout:
    tensors: dict[str, TensorLayout] = field(default_factory=dict)
    used_bytes: int = 0

    def add(self, key, dtype, shape, size, file_offset=-1):
        """原文件与量化后的组共用对齐规则。新生成的张量没有文件偏移。"""
        offset = align_up(self.used_bytes, TENSOR_ALIGNMENT)
        self.tensors[key] = TensorLayout(dtype, shape, size, file_offset, offset)
        self.used_bytes = offset + size

    @property
    def buffer_bytes(self) -> int:
        return align_up(self.used_bytes, PAGE_SIZE)


def read_layout(file, model: str) -> dict[str, LayerLayout]:
    """按文件内的数据顺序分配组内偏移，返回值不代表前向执行顺序。"""
    file_size = file.seek(0, 2)
    file.seek(0)
    header_size = int.from_bytes(file.read(8), "little")
    data_start = 8 + header_size
    if not 0 < header_size <= 100_000_000 or data_start > file_size:
        raise ValueError(f"{model} 的 Safetensors 文件头长度异常")

    header = json.loads(file.read(header_size))
    header.pop("__metadata__", None)
    layers = {}
    cursor = 0
    for key, item in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"][0]):
        dtype = item["dtype"]
        shape = tuple(item["shape"])
        start, end = item["data_offsets"]
        if dtype not in DTYPE_BYTES:
            raise ValueError(f"{key} 不支持的数据类型：{dtype}")
        size = math.prod(shape) * DTYPE_BYTES[dtype]
        if start != cursor or end - start != size or any(dim <= 0 for dim in shape):
            raise ValueError(f"{key} 的形状或文件偏移异常")
        cursor = end

        name = layer_name(model, key)
        layer = layers.setdefault(name, LayerLayout())
        layer.add(key, dtype, shape, size, data_start + start)

    if not layers or data_start + cursor != file_size:
        raise ValueError(f"{model} 的权重数据长度异常")
    return layers
