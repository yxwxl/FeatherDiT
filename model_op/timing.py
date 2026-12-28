"""一次请求的性能统计。只保存 CPU 时间和 CUDA 事件，不延长权重或激活的生命周期。"""

from contextlib import contextmanager
from time import perf_counter

import torch


def mark():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def layer_stats(origin, cpu_origin, records):
    """按层汇总。CPU 相对 perf_counter 起点，GPU 相对 origin，两个时钟不直接相减。"""
    cpu_names = ("allocate", "copy_submit", "compute_submit")
    details = []
    transferred = 0
    for index, (upload, compute, size, timing) in enumerate(records):
        t0, t1 = (origin.elapsed_time(event) for event in upload)
        c0, c1 = (origin.elapsed_time(event) for event in compute)
        transferred += size
        row = {
            "layer": index, "transfer_ms": t1 - t0, "compute_ms": c1 - c0,
            "transfer_start_ms": t0, "compute_start_ms": c0, "overlap_ms": 0.0,
            "transfer_gap_ms": 0.0,
        }
        # 复用已分配的槽位时，无需再次分配显存。
        for name in cpu_names:
            begin, end = timing.cpu.get(name, (None, None))
            row[name + "_ms"] = (end - begin) * 1000 if begin is not None else 0.0
            if begin is not None:
                row[name + "_start_ms"] = (begin - cpu_origin) * 1000
        for name, events in (("slot_wait", timing.slot_wait), ("weights_wait", timing.weights_wait)):
            row[name + "_ms"] = events[0].elapsed_time(events[1]) if events else 0.0
            if events:
                row[name + "_start_ms"] = origin.elapsed_time(events[0])

        # 双缓冲下，本层上传只可能与上一层计算重叠。按两个时间区间的交集计时。
        if index:
            prev = details[-1]
            p0 = prev["compute_start_ms"]
            p1 = p0 + prev["compute_ms"]
            row["overlap_ms"] = max(0.0, min(t1, p1) - max(t0, p0))
            row["transfer_gap_ms"] = max(0.0, t0 - prev["transfer_start_ms"] - prev["transfer_ms"])
        details.append(row)

    transfer = sum(row["transfer_ms"] for row in details)
    compute = sum(row["compute_ms"] for row in details)
    overlap = sum(row["overlap_ms"] for row in details)
    # 从第一层上传到最后一层结束，扣除传输和计算区间的并集。
    span = details[-1]["compute_start_ms"] + details[-1]["compute_ms"] - details[0]["transfer_start_ms"]
    totals = {name + "_ms": round(sum(row[name + "_ms"] for row in details), 3)
              for name in (*cpu_names, "slot_wait", "weights_wait", "transfer_gap")}
    return {
        "layers": len(records),
        **totals,
        "layer_gap_ms": round(max(0.0, span - transfer - compute + overlap), 3),
        "transfer_ms": round(transfer, 3),
        "compute_ms": round(compute, 3),
        "overlap_ms": round(overlap, 3),
        "transfer_hidden_pct": round(100 * overlap / transfer, 2) if transfer else 0.0,
        "transfer_gb_s": round(transferred / (transfer * 1e6), 3) if transfer else 0.0,
        "per_layer": [{key: round(value, 3) for key, value in row.items()} for row in details],
    }


# ---------- Qwen 图文编码 ----------

class QwenTiming:
    """视觉和文本共用一条时间线，全部算子提交完毕后只同步一次。"""

    def __init__(self, device, start, init_ms, tokenizer_ms, switch_ms):
        self.device = device
        self.start = start
        self.init_ms = init_ms
        self.tokenizer_ms = tokenizer_ms
        self.switch_ms = switch_ms
        self.visual_records = []
        self.records = []

        torch.cuda.reset_peak_memory_stats(device)
        self.cpu_origin = perf_counter()
        self.origin = mark()
        self.text_start = self.origin

    def begin_vision(self, names, config, grids):
        self.vision_inputs = names, config, grids
        self.visual_ready = mark()

    def finish(self, inputs, text_ids, condition, pinning):
        end = mark()
        end.synchronize()
        total_ms = (perf_counter() - self.start) * 1000
        peak = torch.cuda.max_memory_allocated(self.device)
        result = {
            "mode": "multimodal" if inputs.spans else "text",
            "weight_pinning": pinning["mode"], "active_group": pinning["active_group"],
            "tokens": inputs.input_ids.numel(), "text_tokens": text_ids.numel(),
            "condition_shape": list(condition.shape),
            "init_ms": round(self.init_ms, 3), "total_ms": round(total_ms, 3),
            "pin_switch_ms": round(self.switch_ms, 3),
            "tokenizer_ms": round(self.tokenizer_ms, 3),
            "embedding_ms": round(self.text_start.elapsed_time(self.embedded), 3),
            "rope_ms": round(self.embedded.elapsed_time(self.prepared), 3),
            "text_ms": round(self.text_start.elapsed_time(end), 3),
            "peak_vram_mb": round(peak / 1024**2, 2),
            **layer_stats(self.origin, self.cpu_origin, self.records),
        }
        if inputs.spans:
            result["vision"] = vision_stats(
                self.origin, self.cpu_origin, self.visual_records,
                *self.vision_inputs, self.visual_ready, self.text_start,
            )
        return result


def vision_stats(origin, cpu_origin, records, names, config, grids, ready, end):
    """视觉按上传组统计。Patch、位置表和 Merger 不计入 Transformer 层数。"""
    timing = layer_stats(origin, cpu_origin, records)
    timing["groups"] = timing.pop("layers")
    timing["per_group"] = timing.pop("per_layer")
    for name, row in zip(names, timing["per_group"], strict=True):
        row["name"] = name
    return {
        "layers": config["depth"],
        "deepstack": config["deepstack_visual_indexes"],
        "tokens_per_image": [h * w for h, w in grids],
        "preprocess_ms": round(origin.elapsed_time(ready), 3),
        "total_ms": round(origin.elapsed_time(end), 3),
        **timing,
    }


# ---------- DiT 采样 ----------

class DiTTiming:
    """按请求收集 CUDA 事件。等最后一步完成再读时间，避免逐层同步。"""

    def __init__(self, start, device):
        self.start = start
        self.cpu_origin = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        self.origin = mark()
        self.records = []
        self.attention = []
        self.steps = []

    @contextmanager
    def attention_timer(self):
        start = mark()
        yield
        self.attention.append((start, mark()))

    def begin_step(self, sigma, caches):
        reused = sum(cache is not None for cache in caches)
        self.steps.append((mark(), sigma, reused))

    def finish(self, layout, caches, latents):
        end = mark()
        end.synchronize()
        total_ms = (perf_counter() - self.start) * 1000
        peak = torch.cuda.max_memory_allocated(latents.device)

        # 连续统计全部主干层，下一步第 0 层与上一步末层的传输重叠也计入。
        timing = layer_stats(self.origin, self.cpu_origin, self.records)
        layers = timing["per_layer"]
        depth = len(caches)
        steps = []
        for i, (start, sigma, reused) in enumerate(self.steps):
            stop = self.steps[i + 1][0] if i + 1 < len(self.steps) else end
            span = slice(i * depth, (i + 1) * depth)
            transfer = sum(row["transfer_ms"] for row in layers[span])
            overlap = sum(row["overlap_ms"] for row in layers[span])
            attention = sum(a.elapsed_time(b) for a, b in self.attention[span])
            steps.append({
                "step": i + 1, "sigma": sigma, "ms": round(start.elapsed_time(stop), 3),
                "query_tokens": layout.target + (0 if i else layout.prefix),
                "kv_built": depth - reused, "kv_reused": reused,
                "attention_ms": round(attention, 3), "transfer_ms": round(transfer, 3),
                "transfer_hidden_pct": round(100 * overlap / transfer, 2) if transfer else 0.0,
            })

        first = self.steps[0][0]
        return {
            "status": "completed", "layers": depth, "steps": steps,
            "prefix_tokens": layout.prefix, "target_tokens": layout.target,
            "latent_shape": list(latents.shape),
            "pin_switch_ms": round((self.cpu_origin - self.start) * 1000, 3),
            "setup_ms": round(self.origin.elapsed_time(first), 3),
            "steps_ms": round(first.elapsed_time(end), 3), "total_ms": round(total_ms, 3),
            "attention_ms": round(sum(row["attention_ms"] for row in steps), 3),
            "transfer_ms": timing["transfer_ms"], "compute_ms": timing["compute_ms"],
            "transfer_hidden_pct": timing["transfer_hidden_pct"],
            "transfer_gb_s": timing["transfer_gb_s"],
            "kv_cache_mb": round(sum(cache.nbytes for cache in caches) / 1024**2, 2),
            "peak_vram_mb": round(peak / 1024**2, 2),
        }


# ---------- VAE 与整次生成 ----------

@contextmanager
def vae_stage(info, stage, device):
    """多张参考图共用编码阶段的峰值。解码返回 CPU 图片时已经完成同步。"""
    begin = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    yield
    if stage == "encode":
        torch.cuda.current_stream(device).synchronize()
    info[stage + "_ms"] = round((perf_counter() - begin) * 1000, 3)
    info[stage + "_peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / 1024**2, 2)


def summarize(stats):
    """保持旧接口的顶层 Qwen 字段，另行汇总整次任务的峰值与清理耗时。"""
    info = stats["vae"]
    info["peak_vram_mb"] = max(info["encode_peak_vram_mb"], info["decode_peak_vram_mb"])
    info["total_ms"] = round(info["encode_ms"] + info["decode_ms"], 3)
    stats["pipeline_peak_vram_mb"] = max(
        stats["peak_vram_mb"], stats["dit"]["peak_vram_mb"], info["peak_vram_mb"])
    stats["cleanup_ms"] = round(sum(item["elapsed_ms"] for item in stats["cleanup"].values()), 3)
