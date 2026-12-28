"""Qwen 的 Embedding 行布局。INT8 行与 FP32 系数共用一块缓冲区。"""

import torch


HIDDEN = 4096
ROW_BYTES = HIDDEN + 4  # 每个 Token 对应一行 INT8 和一个 FP32 系数


def views(buffer):
    """前段为全部权重行，后段为全部系数。CPU 选行和 GPU 查表使用同一布局。"""
    rows = buffer.numel() // ROW_BYTES
    split = rows * HIDDEN
    return (buffer[:split].view(torch.int8).view(rows, HIDDEN),
            buffer[split:].view(torch.float32).view(rows, 1))


def gather(model, ids):
    """按 Token 顺序直接写入锁页内存，只选取本次请求使用的行。"""
    if ids.device.type != "cpu" or ids.dtype != torch.long or ids.ndim != 1 or not ids.numel():
        raise ValueError("Token ID 必须为非空的一维 CPU int64 张量")

    table = model["model.embed_tokens.weight"]
    scales = model["model.embed_tokens.weight_scale"]
    if (table.dtype != torch.int8 or table.ndim != 2 or table.shape[1] != HIDDEN
            or scales.dtype != torch.float32 or scales.shape != (table.shape[0], 1)):
        raise ValueError("当前 Embedding 需要 INT8 权重与 FP32 缩放系数")

    host = torch.empty(ids.numel() * ROW_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True)
    rows, factors = views(host)
    torch.index_select(table, 0, ids, out=rows)
    torch.index_select(scales, 0, ids, out=factors)
    return host
