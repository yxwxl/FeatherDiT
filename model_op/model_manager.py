"""CPU 保留全部权重，支持全局、分组或主干常驻锁页。双显存槽交替预取。"""

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter

import torch

from . import embedding
from .model_loader import LayerWeights, ModelWeights


BACKBONE_PREFIXES = {"qwen-vl": "model.layers.", "dit": "transformer_blocks."}


def pin_target(mode: str, group: str = "other") -> str:
    """只有 grouped 需要根据当前模型切换锁页范围。"""
    if mode == "global":
        return "all"
    if mode == "backbone":
        return "backbone"
    if mode != "grouped":
        raise ValueError("pinning.mode 只能是 global、grouped 或 backbone")
    if group not in ("dit", "other"):
        raise ValueError("分组锁页仅支持 dit 或 other")
    return group


@dataclass
class LayerTiming:
    """只保留本次上传和计算的时间及事件，不持有权重。"""

    cpu: dict[str, tuple[float, float]] = field(default_factory=dict)
    slot_wait: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
    weights_wait: tuple[torch.cuda.Event, torch.cuda.Event] | None = None

    def finish(self, name, start):
        self.cpu[name] = (start, perf_counter())

    @staticmethod
    def stream_wait(stream, event):
        """用同一流上的两个事件测量等待时间。"""
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        before.record(stream)
        stream.wait_event(event)
        after.record(stream)
        return before, after


@dataclass
class GPULayer(LayerWeights):
    """整组显存及偏移表。按原始权重名取张量时只创建视图。"""

    # 只保留这次 H2D 的起止事件，槽位复用后仍可独立读取时间。
    transfer_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
    timing: LayerTiming | None = None


@dataclass
class _Slot:
    buffer: torch.Tensor | None = None
    key: tuple[str, str] | None = None
    events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
    timing: LayerTiming | None = None
    used: torch.cuda.Event | None = None   # 上一次计算结束后才允许覆盖


class ModelManager:
    def __init__(self, models: dict[str, ModelWeights], device="cuda:0", *, pin_mode="grouped"):
        pin_target(pin_mode)
        self.models = models
        self.device = torch.device(device)
        self.transfer = None
        self._current, self._next = _Slot(), _Slot()
        self._compute = None
        self._closed = False
        self._registered: dict[int, torch.Tensor] = {}  # 强引用保留原 mmap，不复制权重
        self.pin_mode = pin_mode
        self._pin_info = None

    # ---------- 启动和模块切换时原地锁页 ----------

    @property
    def pinning(self) -> dict:
        return self._pin_info or {"mode": self.pin_mode, "active_group": None,
                                  "models": [], "groups": 0, "bytes": 0}

    def _pin_layers(self, group: str):
        """按模型选择原缓冲区。未锁页的视觉、VAE 和辅助权重仍可按需上传。"""
        for model, weights in self.models.items():
            if group == "dit" and model != "dit":
                continue
            if group == "other" and model == "dit":
                continue
            prefix = BACKBONE_PREFIXES.get(model) if group == "backbone" else ""
            if prefix is None:
                continue
            for name, layer in weights.layers.items():
                if prefix and not (name.startswith(prefix) and name[len(prefix):].isdigit()):
                    continue
                yield model, name, layer.buffer

    def pin_group(self, group: str) -> dict:
        """主干常驻时，Qwen 和 DiT 的调度命中同一组，直到 close 才解锁。"""
        if self._closed:
            raise RuntimeError("管理器已关闭")
        group = pin_target(self.pin_mode, group)
        if self._pin_info and self._pin_info["active_group"] == group:
            return self._pin_info
        if self._compute is not None:
            raise RuntimeError("请先释放当前层，再切换锁页组")

        layers = list(self._pin_layers(group))
        if not layers and group != "backbone":
            raise ValueError(f"锁页组 {group} 没有已加载的模型")

        start = perf_counter()
        # 等待旧组的传输全部完成，避免切换时两组同时占用锁页额度。
        if self.transfer is not None:
            self.transfer.synchronize()
        for slot in (self._current, self._next):
            # 清除旧组的预取标记，保留显存及上一次计算结束事件。
            slot.key = slot.events = slot.timing = None
        self._unpin()
        released = perf_counter()
        total = 0
        by_model = {}
        try:
            with torch.cuda.device(self.device):
                runtime = torch.cuda.cudart()
                for model, name, buffer in layers:
                    ptr = buffer.data_ptr()
                    if ptr in self._registered:
                        continue
                    size = buffer.numel() * buffer.element_size()
                    try:
                        torch.cuda.check_error(runtime.cudaHostRegister(ptr, size, 0))
                    except Exception as exc:
                        raise RuntimeError(
                            f"{model}/{name} 锁页失败，当前组 {size / 2**20:.2f} MiB，"
                            f"已注册 {len(self._registered)} 组、{total / 2**30:.2f} GiB"
                        ) from exc
                    self._registered[ptr] = buffer
                    total += size
                    info = by_model.setdefault(model, {"groups": 0, "bytes": 0})
                    info["groups"] += 1
                    info["bytes"] += size
        except BaseException:
            # 清理失败也保留最初的注册异常，不让 finally 再次解锁同一批地址。
            self._unpin(rollback=True)
            raise

        self._pin_info = {
            "mode": self.pin_mode, "active_group": group, "models": list(by_model),
            "by_model": by_model,
            "groups": len(self._registered), "bytes": total,
            "release_ms": round((released - start) * 1000, 3),
            "seconds": round(perf_counter() - start, 3),
        }
        return self._pin_info

    def _unpin(self, *, rollback=False):
        """解锁本管理器注册的地址。CPU 原始缓冲区始终由 models 持有。"""
        self._pin_info = None
        if not self._registered:
            return
        errors = []
        with torch.cuda.device(self.device):
            runtime = torch.cuda.cudart()
            for ptr in reversed(list(self._registered)):
                try:
                    torch.cuda.check_error(runtime.cudaHostUnregister(ptr))
                    del self._registered[ptr]
                except Exception as exc:
                    errors.append(exc)
        if errors:
            self._closed = True  # 注册状态不确定，禁止继续切换或重复清理
            if rollback:
                logging.error("锁页回滚时 %d 组解锁失败，首个错误为 %s", len(errors), errors[0])
                return
            raise RuntimeError(f"{len(errors)} 组模型权重解锁失败") from errors[0]

    # ---------- 独立传输流，直接从原始权重异步拷贝 ----------

    def _ensure_transfer(self):
        if self.transfer is None:
            self.transfer = torch.cuda.Stream(device=self.device)
            self.device = self.transfer.device

    def _request(self, slot: _Slot, model: str, name: str):
        if slot.key == (model, name):
            return
        source = self.models[model].layers[name].buffer
        self._ensure_transfer()
        size = source.numel()  # 组缓冲区统一为 uint8
        timing = LayerTiming()
        slot.key = None
        with torch.cuda.device(self.device), torch.cuda.stream(self.transfer):
            if slot.used is not None:
                timing.slot_wait = timing.stream_wait(self.transfer, slot.used)
            if slot.buffer is None or slot.buffer.numel() < size:
                start = perf_counter()
                slot.buffer = torch.empty(size, dtype=torch.uint8, device=self.device)
                timing.finish("allocate", start)

            copy_begin = torch.cuda.Event(enable_timing=True)
            ready = torch.cuda.Event(enable_timing=True)
            copy_begin.record(self.transfer)
            start = perf_counter()
            slot.buffer[:size].copy_(source, non_blocking=True)
            timing.finish("copy_submit", start)
            ready.record(self.transfer)

        slot.events = (copy_begin, ready)
        slot.timing = timing
        slot.key = (model, name)

    # ---------- Qwen 文本 Embedding ----------

    # 供独立的传输基准按同一布局读取视图。
    _embedding_views = staticmethod(embedding.views)

    def gather_embedding(self, ids: torch.Tensor) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("管理器已关闭")
        return embedding.gather(self.models["qwen-vl"], ids)

    def load_embedding(self, ids: torch.Tensor):
        """临时选行在当前计算流上传，不占用整层预取槽。调用方用完释放两个视图即可。"""
        if self._pin_info and self._pin_info["active_group"] == "dit":
            self.pin_group("other")
        host = self.gather_embedding(ids)
        return self._embedding_views(host.to(self.device, non_blocking=True))

    # ---------- 整层加载、释放和预取 ----------

    def load_layer(self, model: str, name: str) -> GPULayer:
        """命中预取时直接复用槽位，由 GPU 计算流等待传输就绪。"""
        if self._closed or self._compute is not None:
            raise RuntimeError("管理器已关闭或上一层尚未释放")

        self.pin_group("dit" if model == "dit" else "other")
        slot = self._current
        self._request(slot, model, name)
        stream = torch.cuda.current_stream(self.device)
        slot.timing.weights_wait = LayerTiming.stream_wait(stream, slot.events[1])

        layer = self.models[model].layers[name]
        self._compute = stream
        return GPULayer(slot.buffer[:layer.buffer.numel()], layer.tensors, slot.events, slot.timing)

    def release_layer(self, model: str, name: str):
        """当前层算子提交完毕后调用。保留显存供下一轮覆盖。"""
        slot = self._current
        if self._compute is None or slot.key != (model, name):
            raise RuntimeError(f"当前没有在使用 {model}/{name}")

        slot.used = self._compute.record_event()
        slot.key = slot.events = slot.timing = None
        self._compute = None
        self._current, self._next = self._next, slot

    @contextmanager
    def schedule_layer(self, model: str, name: str, next_layer: str | None = None):
        """在当前 CUDA 流计算，后台预取下一组。离开 with 后视图失效。"""
        with torch.cuda.device(self.device):
            layer = self.load_layer(model, name)
            try:
                if next_layer is not None:
                    self._request(self._next, model, next_layer)
                yield layer
            finally:
                self.release_layer(model, name)

    def release_slots(self):
        """阶段切换时归还双槽。分配它们的传输流须先等最后一次计算读完。"""
        if self._compute is not None:
            raise RuntimeError("当前权重仍在使用")
        for slot in (self._current, self._next):
            if slot.used is not None:
                self.transfer.wait_event(slot.used)
        self._current, self._next = _Slot(), _Slot()

    def memory_snapshot(self) -> dict:
        """单位为 MiB。前三项属于本进程的 PyTorch 分配器，最后一项为 CUDA 整卡读数。"""
        allocated = torch.cuda.memory_allocated(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        free, total = torch.cuda.mem_get_info(self.device)
        return {
            "allocated_mib": round(allocated / 2**20, 3),
            "reserved_mib": round(reserved / 2**20, 3),
            "cached_mib": round((reserved - allocated) / 2**20, 3),
            "device_used_mib": round((total - free) / 2**20, 3),
        }

    def cleanup_stage(self) -> dict:
        """仅在模型阶段结束后调用。保留仍被下一阶段引用的张量及 CPU 锁页权重。"""
        start = perf_counter()
        with torch.cuda.device(self.device):
            before = self.memory_snapshot()
            self.release_slots()
            # 等待计算流与预取流全部完成，再把分配器中可释放的空闲块归还给驱动。
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            after = self.memory_snapshot()
        return {
            "before": before,
            "after": after,
            "released_mib": round(before["reserved_mib"] - after["reserved_mib"], 3),
            "elapsed_ms": round((perf_counter() - start) * 1000, 3),
        }

    @contextmanager
    def resident_layers(self, model: str, names):
        """多条图像条带共用一组权重。仅在本阶段上传一次，结束时统一释放。"""
        if self._closed or self._compute is not None:
            raise RuntimeError("管理器已关闭或上一层尚未释放")
        self.pin_group("dit" if model == "dit" else "other")
        self.release_slots()
        with torch.cuda.device(self.device):
            self._ensure_transfer()
            self._compute = torch.cuda.current_stream(self.device)
            weights = {}
            try:
                with torch.cuda.stream(self.transfer):
                    for name in names:
                        source = self.models[model].layers[name]
                        buffer = source.buffer.to(self.device, non_blocking=True)
                        layer = GPULayer(buffer, source.tensors)
                        weights.update((key, layer[key]) for key in source.tensors)
                self._compute.wait_stream(self.transfer)
                yield weights
            finally:
                self.transfer.wait_stream(self._compute)
                weights.clear()
                self._compute = None

    # ---------- 服务退出时统一解锁 ----------

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.transfer is not None:
            # 包含已提交但未被消费的预取，确保 DMA 完成后才解除映射。
            torch.cuda.synchronize(self.device)
        self._current, self._next = _Slot(), _Slot()
        self._compute = self.transfer = None
        self._unpin()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
