"""DiT 采样计划。读取 Flow Match 时间步并初始化噪声，最后一步回到 sigma=0。"""

import json
from pathlib import Path

import torch


class Scheduler:
    def __init__(self, model_index: Path):
        config = json.loads(model_index.read_text(encoding="utf-8"))
        self.sigmas = tuple(config["sample_sigmas"])
        if not self.sigmas or self.sigmas[0] != 1 or self.sigmas[-1] <= 0:
            raise ValueError("sample_sigmas 需要从 1 开始，不包含终点 0")
        self.steps = tuple(zip(self.sigmas, (*self.sigmas[1:], 0.0)))
        if any(a <= b for a, b in self.steps):
            raise ValueError("sample_sigmas 必须严格递减")

    @staticmethod
    def init_noise(tokens, device, generator=None):
        """每个目标位置对应 64 个 latent 通道。"""
        return torch.randn((tokens, 64), device=device, dtype=torch.float32,
                           generator=generator).bfloat16()
