"""串行调度一次生图任务。控制层预取、阶段切换和显存释放。"""

import logging
import traceback
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image

from model_op import dit, language, tokenizer, vae, vision
from model_op.mask import EditMask, LatentMask, inference_size
from model_op.model_manager import ModelManager
from model_op.scheduler import Scheduler
from model_op.timing import DiTTiming, QwenTiming, mark as _mark, summarize, vae_stage


class Pipeline:
    """串行执行一个生图请求。跨请求复用调度器和算子，激活及 KV 仅在本次请求内持有。"""

    def __init__(self, models, dit_dir: Path, *, qwen_dir=None, vae_dir=None, pin_mode="grouped"):
        # 服务启动时注册一次，三个模型共享同一份权重和显存管理器。
        self.qwen_dir = qwen_dir or dit_dir.parent / "qwen-vl"
        self.scheduler = Scheduler(dit_dir / "model_index.json")
        self.manager = ModelManager(models, pin_mode=pin_mode)
        self.last_cleanup = {}  # /status 仅保存最近一次请求的显存统计，不保存张量
        self.language = None  # 首次请求初始化，文本和视觉共用算子实例
        self.vae = None
        if "vae" in models:
            self.vae = vae.VAE(vae_dir or dit_dir.parent / "vae", self.manager.device)

    def close(self):
        self.manager.close()

    @contextmanager
    def _layer(self, names, index, records, *, model="qwen-vl", following=None):
        """当前计算流等待本组就绪，传输流预取下一组。只保存计时信息。"""
        if index + 1 < len(names):
            following = names[index + 1]
        with self.manager.schedule_layer(model, names[index], following) as layer:
            if records is None:
                yield layer
                return
            begin = _mark()
            submitted = perf_counter()
            yield layer
            layer.timing.finish("compute_submit", submitted)
            records.append((layer.transfer_events, (begin, _mark()), layer.buffer.numel(), layer.timing))

    # ---------- Qwen 条件编码 ----------

    def _encode_vision(self, images, grids, config, timing):
        """多图共享同一轮权重传输。纯文本请求跳过整个视觉阶段。"""
        names = vision.layer_names(config)
        visual = vision.Vision(images, grids, config, self.language.ops, self.manager.device)
        timing.begin_vision(names, config, grids)
        for i, name in enumerate(names):
            with self._layer(names, i, timing.visual_records) as layer:
                visual.forward_group(layer, name)
        timing.text_start = _mark()
        return visual

    def _prepare_text(self, images, grids, inputs, text_ids, positions, timing):
        """只上传文本行。视觉特征合并后，保留前几层需要的 DeepStack 输出。"""
        deepstack = []
        if images:
            config = tokenizer.model_config(self.qwen_dir)
            visual = self._encode_vision(images, grids, config["vision_config"], timing)
            deepstack = visual.deepstack

        hidden = self.language.embedding(*self.manager.load_embedding(text_ids))
        if images:
            hidden = self.language.merge_images(hidden, inputs.spans, visual.hidden)
            del visual
        timing.embedded = _mark()

        if images:
            scaling = config["text_config"]["rope_scaling"]
            rope = self.language.multimodal_rope(hidden, positions, scaling["mrope_section"])
        else:
            rope = self.language.rope_table(hidden)
        timing.prepared = _mark()
        return hidden, rope, deepstack

    @torch.inference_mode()
    def encode_condition(self, prompt: str, images: list[Image.Image], stats: dict, *, return_inputs=False):
        """返回有效文本条件。DiT 还需同一次分词产生的参考图位置。"""
        device = self.manager.device
        init_ms = 0.0
        if self.language is None:
            start = perf_counter()
            with torch.cuda.device(device):
                self.language = language.Language()
            init_ms = (perf_counter() - start) * 1000

        start = perf_counter()
        grids = [vision.image_grid(image) for image in images]
        inputs = tokenizer.prepare(prompt, grids, folder=self.qwen_dir)
        text_ids = inputs.text_ids()
        positions = inputs.positions() if images else None
        tokenizer_ms = (perf_counter() - start) * 1000

        switch_start = perf_counter()
        pinning = self.manager.pin_group("other")
        switch_ms = (perf_counter() - switch_start) * 1000

        with torch.cuda.device(device):
            timing = QwenTiming(device, start, init_ms, tokenizer_ms, switch_ms)
            hidden, rope, deepstack = self._prepare_text(images, grids, inputs, text_ids, positions, timing)

            for i in range(len(language.LAYERS)):
                with self._layer(language.LAYERS, i, timing.records) as layer:
                    hidden = self.language.forward_layer(layer, i, hidden, rope)
                    if i < len(deepstack):
                        self.language.add_deepstack(hidden, inputs.spans, deepstack[i])
                        deepstack[i].clear()

            # 保留最后一层隐藏状态，跳过 model.norm 和 lm_head。
            condition = self.language.condition(hidden, inputs.drop_prefix).unsqueeze(0)
            stats.update(timing.finish(inputs, text_ids, condition, pinning))
            return (condition, inputs) if return_inputs else condition

    # ---------- DiT 采样与 KV 复用 ----------

    @torch.inference_mode()
    def denoise(self, width, height, condition, inputs, references=(), *,
                generator=None, stats=None, mask: LatentMask | None = None):
        """根据 Qwen 条件和可选的 VAE 参考图 latent，返回 [目标位置数, 64] BF16。"""
        device = self.manager.device
        dit.validate_inputs(width, height, condition, inputs, references, device)

        with torch.cuda.device(device):
            start = perf_counter()
            self.manager.pin_group("dit")
            timing = DiTTiming(start, device) if stats is not None else None
            records = timing.records if timing else None
            options = {"attention_timer": timing.attention_timer} if timing else {}

            model = dit.DiT(inputs, (height // 16, width // 16))
            latents = self.scheduler.init_noise(model.layout.target, device, generator)
            # Euler 返回新张量，遮罩模式只需保留初始噪声引用，无需复制。
            noise = latents if mask is not None else None

            # 辅助矩阵在本次请求内只量化一次。最后一组上传时预取第 0 层。
            for name, following in zip(dit.AUX, (*dit.AUX[1:], dit.LAYERS[0])):
                with self.manager.schedule_layer("dit", name, following) as layer:
                    model.prepare_aux(layer)

            caches = [None] * len(dit.LAYERS)
            for step, (sigma, next_sigma) in enumerate(self.scheduler.steps):
                if timing:
                    timing.begin_step(sigma, caches)
                hidden, modulation, time = model.begin_step(
                    latents, sigma, condition if step == 0 else None, references)

                # 本步最后一层计算时，提前传输下一步的第 0 层。
                following = dit.LAYERS[0] if next_sigma else None
                for i in range(len(dit.LAYERS)):
                    with self._layer(dit.LAYERS, i, records, model="dit", following=following) as layer:
                        hidden, caches[i] = dit.forward_block(
                            model.ops, layer, i, hidden, modulation, model.layout, caches[i], **options)

                latents = model.end_step(hidden, time, latents, sigma, next_sigma)
                del hidden, modulation, time
                if mask is not None:
                    latents = mask.apply(latents, noise, next_sigma)

            if timing:
                stats.update(timing.finish(model.layout, caches, latents))
            return latents

    # ---------- VAE 权重调度 ----------

    def _vae_chain(self, x, steps):
        """整图阶段复用双槽预取。每层只返回特征，不保留槽内权重视图。"""
        names = tuple(name for name, _ in steps)
        for i, (name, compute) in enumerate(steps):
            with self._layer(names, i, None, model="vae") as layer:
                x = compute(x, layer, name)
        return x

    def _encode_image(self, image):
        tiles = self.manager.resident_layers("vae", vae.ENC_TILES)
        return self.vae.encode(image, self._vae_chain, tiles)

    def _decode_image(self, latent, size):
        tiles = self.manager.resident_layers("vae", vae.DEC_TILES)
        return self.vae.decode(latent, size, self._vae_chain, tiles)

    def _encode_references(self, images, spans, edit, size, stats):
        """参考图按上传顺序与 Qwen 对齐。编辑底图单独对齐到目标画幅。"""
        references = [
            self._encode_image(vision.reference_image(image, span))
            for image, span in zip(images, spans, strict=True)
        ]
        if edit is None:
            return references, None

        # 扩图的参考图和底图可能同尺寸但内容不同。仅同一张图且无需补边时复用。
        reuse = images[edit.index] is edit.original and edit.original.size == size
        source = references[edit.index] if reuse else self._encode_image(edit.pad(edit.original, size))
        stats["mask"] = {"image_index": edit.index + 1, "reused_latent": reuse}
        return references, edit.prepare(size, source)

    # ---------- 请求生命周期 ----------

    def _generate(self, width, height, prompt, images, stats, edit=None):
        """每阶段结束先释放局部张量，再清理显存。跨阶段仅保留下游需要的结果。"""
        device = self.manager.device
        size = (width, height)
        cleanup = stats["cleanup"]

        condition, inputs = self.encode_condition(prompt, images, stats, return_inputs=True)
        cleanup["qwen_vl"] = self.manager.cleanup_stage()

        info = {"encode_ms": 0.0, "encode_peak_vram_mb": 0.0}
        stats["vae"] = info
        references, mask = [], None
        if images:
            with vae_stage(info, "encode", device):
                references, mask = self._encode_references(images, inputs.spans, edit, size, stats)
            cleanup["vae_encode"] = self.manager.cleanup_stage()
        info["reference_shapes"] = [list(ref.shape) for ref in references]

        stats["dit"] = {}
        latent = self.denoise(width, height, condition, inputs, references, stats=stats["dit"], mask=mask)
        del condition, references, inputs, mask
        cleanup["dit"] = self.manager.cleanup_stage()

        with vae_stage(info, "decode", device):
            output = self._decode_image(latent, size)
        del latent
        cleanup["vae_decode"] = self.manager.cleanup_stage()
        return output

    @torch.inference_mode()
    def create_image(self, width: int, height: int, prompt: str, images: list[Image.Image],
                     *, edit: EditMask | None = None) -> tuple[Image.Image, dict]:
        """返回 CPU 图片与推理统计。调用方自行决定保存或传输格式。"""
        if self.vae is None:
            raise RuntimeError("生成图片需要加载 VAE 权重")
        if edit is not None and (not 0 <= edit.index < len(images) or edit.original.size != (width, height)):
            raise ValueError("强制遮罩需要有效底图，且输出尺寸必须与底图一致")

        # DiT 要求 32 对齐。精确画幅仅在输出端裁去多余像素，避免缩放成图。
        self.last_cleanup = {}
        canvas = inference_size((width, height))
        stats = {"cleanup": self.last_cleanup, "inference_size": canvas}

        try:
            output = self._generate(*canvas, prompt, images, stats, edit)
        except Exception as exc:
            # 失败请求的回溯也会引用已退出函数的局部张量。清掉这些引用再归还缓存。
            traceback.clear_frames(exc.__traceback__)
            try:
                self.last_cleanup["error"] = self.manager.cleanup_stage()
            except Exception:
                logging.exception("请求失败后清理显存出错")
            raise
        summarize(stats)

        if output.size != (width, height):
            left, top = (canvas[0] - width) // 2, (canvas[1] - height) // 2
            output = output.crop((left, top, left + width, top + height))
        if edit is not None:
            begin = perf_counter()
            output = edit.composite(output)
            stats["mask"]["composite_ms"] = round((perf_counter() - begin) * 1000, 3)
        return output, stats
