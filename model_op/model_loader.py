"""按层加载 CPU 权重。锁页前转换视觉投影和 VAE 的部分卷积。"""

import mmap
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch

from .layer_layout import LayerLayout, TensorLayout, read_layout


DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "I8": torch.int8, "U8": torch.uint8}
DTYPE_NAMES = {value: name for name, value in DTYPES.items()}


@dataclass
class LayerWeights:
    buffer: torch.Tensor               # 连续 uint8 内存，供整组传输
    tensors: dict[str, TensorLayout]   # 权重或缩放系数名称 -> 组内偏移、形状、类型等

    def __getitem__(self, key: str) -> torch.Tensor:
        item = self.tensors[key]
        raw = self.buffer.narrow(0, item.offset, item.nbytes)
        return raw.view(DTYPES[item.dtype]).view(item.shape)

    def __contains__(self, key: str) -> bool:
        return key in self.tensors


class ModelWeights(dict):
    """weights[key] 直接取得张量视图，weights.layers[name] 取得整组。"""

    def __init__(self):
        super().__init__()
        self.layers: dict[str, LayerWeights] = {}


def _allocate(weights, name, layout):
    """匿名映射按系统页对齐，张量视图持有映射，整组可直接锁页和传输。"""
    memory = mmap.mmap(-1, layout.buffer_bytes)
    buffer = torch.frombuffer(memory, dtype=torch.uint8)
    layer = LayerWeights(buffer, layout.tensors)
    weights.layers[name] = layer
    for key in layout.tensors:
        weights[key] = layer[key]
    return memory


def _read_weights(path, model):
    """按文件顺序读取。返回前释放临时 memoryview，允许逐层替换原始缓冲区。"""
    weights = ModelWeights()
    targets = []

    with path.open("rb", buffering=0) as file:
        layout = read_layout(file, model)
        for name, layer in layout.items():
            memory = _allocate(weights, name, layer)
            for key, item in layer.tensors.items():
                start_byte = item.offset
                end_byte = start_byte + item.nbytes
                targets.append((item.file_offset, key, memoryview(memory)[start_byte:end_byte]))

        # 文件中同一层的不同精度权重可能分散存放，按源偏移顺序读取。
        for offset, key, target in sorted(targets):
            if file.tell() != offset:
                file.seek(offset)
            if file.readinto(target) != len(target):
                raise EOFError(f"{path.name} 中的 {key} 数据不完整")

    return weights


# ---------- 按模型提供的规则逐组重排 ----------

@torch.no_grad()
def _pack_layer(weights, name, projections, pack):
    """只在 GPU 临时处理一组。按新形状重排 CPU 缓冲区，原文件保持不变。"""
    tensors = {key: weights[key] for key in weights.layers[name].tensors}
    for proj in projections:
        key = f"{name}.{proj}.weight"
        tensors[key], tensors[key + "_scale"] = pack(tensors[key].to("cuda:0"))

    layout = LayerLayout()
    for key, value in tensors.items():
        size = value.numel() * value.element_size()
        layout.add(key, DTYPE_NAMES[value.dtype], tuple(value.shape), size)
    _allocate(weights, name, layout)
    for key, value in tensors.items():
        weights[key].copy_(value)


def _pack_weights(weights, model, pack_vision, pack_vae):
    """量化范围和算子由模型定义。单独读取原始权重时无需导入计算模块。"""
    start = perf_counter()
    if model == "qwen-vl" and pack_vision:
        from .vision import packing_plan
        metric = "vision_pack_seconds"
    elif model == "vae" and pack_vae:
        from .vae import packing_plan
        metric = "vae_pack_seconds"
    else:
        return {}

    for name, projections, pack in packing_plan(weights.layers):
        _pack_layer(weights, name, projections, pack)
    return {metric: round(perf_counter() - start, 3)}


# ---------- 加载与统计 ----------

def load_model(path: Path, model: str | None = None, *, pack_vision=False, pack_vae=False):
    """单独读取默认保持原始精度。服务启动时按模型启用预处理。"""
    start = perf_counter()
    model = model or path.parent.name
    weights = _read_weights(path, model)
    packing = _pack_weights(weights, model, pack_vision, pack_vae)

    tensor_bytes = sum(t.numel() * t.element_size() for t in weights.values())
    buffer_bytes = sum(layer.buffer.numel() for layer in weights.layers.values())
    dtypes = Counter(str(tensor.dtype) for tensor in weights.values())

    info = {
        "file_bytes": path.stat().st_size,
        "tensor_bytes": tensor_bytes,
        "tensor_count": len(weights),
        "layer_count": len(weights.layers),
        "buffer_bytes": buffer_bytes,
        "padding_bytes": buffer_bytes - tensor_bytes,
        "dtypes": dict(dtypes),
        "load_seconds": round(perf_counter() - start, 3),
        **packing,
    }
    return weights, info


def load_models(model_paths: dict, root: Path):
    """按配置顺序加载所有权重，路径相对于项目根目录。"""
    start = perf_counter()
    models = {}
    details = {}

    for name, relative_path in model_paths.items():
        print(f"正在加载 {name} ...", flush=True)
        weights, info = load_model(root / relative_path, name,
                                   pack_vision=(name == "qwen-vl"), pack_vae=(name == "vae"))
        models[name] = weights
        details[name] = {"path": relative_path, **info}
        print(f"{name} 加载完成，{info['tensor_bytes'] / 1024**3:.2f} GiB，"
              f"耗时 {info['load_seconds']:.3f} 秒", flush=True)

    summary = {
        "device": "cpu",
        "models": details,
        "total_tensor_bytes": sum(item["tensor_bytes"] for item in details.values()),
        "total_buffer_bytes": sum(item["buffer_bytes"] for item in details.values()),
        "total_load_seconds": round(perf_counter() - start, 3),
    }
    return models, summary
