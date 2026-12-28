"""单图生成任务的联合序列布局。只保存一份 RoPE 表和逐行可见长度。"""

from dataclasses import dataclass

import torch

from compute.dit.ops import HIDDEN, DiTOps


@dataclass(frozen=True)
class Layout:
    # 每段为 (原条件起点, 原条件终点, latent 高, latent 宽)，文本段高宽为零。
    segments: tuple
    prefix: int
    target: int
    rope: tuple[torch.Tensor, torch.Tensor]
    limits: torch.Tensor

    @classmethod
    def from_qwen(cls, inputs, target_hw, ops: DiTOps):
        """inputs 为 tokenizer.prepare 的结果，target_hw 以 VAE latent 网格计。"""
        length = inputs.input_ids.numel() - inputs.drop_prefix
        segments, cursor = [], 0
        for span in inputs.spans:
            start, stop = span.start - inputs.drop_prefix, span.end - inputs.drop_prefix
            if min(span.rows, span.cols) <= 0 or not cursor <= start < stop <= length:
                raise ValueError("Qwen 图像位置与截断后的条件序列不一致")
            if cursor < start:
                segments.append((cursor, start, 0, 0))
            segments.append((start, stop, 2 * span.rows, 2 * span.cols))
            cursor = stop
        if cursor < length:
            segments.append((cursor, length, 0, 0))

        h, w = target_hw
        if min(h, w) <= 0 or length <= 0:
            raise ValueError("条件序列和目标网格不能为空")
        grids = [(rows * cols or b - a, rows, cols) for a, b, rows, cols in segments]
        prefix = sum(count for count, _, _ in grids)
        n = prefix + h * w
        if n * HIDDEN > 2**31 - 1:
            raise ValueError("联合序列超出当前 CUDA 算子的 32 位索引范围")
        rope, limits = ops.positions([*grids, (h * w, h, w)])
        return cls(tuple(segments), prefix, h * w, rope, limits)

    def join(self, text, references, target):
        """将已投影的参考图替换到原图像区间，目标图放在序列末尾。"""
        if target.shape != (self.target, HIDDEN) or text.shape != (self.segments[-1][1], HIDDEN):
            raise ValueError("输入应为投影后的 [tokens,4096]，文本仍包含原图像占位")
        parts, index = [], 0
        for start, end, h, w in self.segments:
            if h:
                if index >= len(references) or references[index].shape != (h * w, HIDDEN):
                    raise ValueError("参考图 latent 必须与 Qwen 使用同一尺寸及顺序")
                parts.append(references[index])
                index += 1
            else:
                parts.append(text[start:end])
        if index != len(references):
            raise ValueError("参考图数量不匹配")
        return torch.cat([*parts, target], dim=0)

    def tables(self, cached):
        if cached:
            return self.rope[0][self.prefix:], self.rope[1][self.prefix:]
        return self.rope
