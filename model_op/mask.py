"""强制遮罩。原图和选区保留在 CPU，采样阶段只使用目标网格上的两个张量。"""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageChops, ImageFilter


def inference_size(size):
    """参考画布与 DiT 共用 32 像素对齐规则，最后居中裁回请求尺寸。"""
    return tuple((side + 31) // 32 * 32 for side in size)


@dataclass
class LatentMask:
    source: torch.Tensor
    editable: torch.Tensor

    def apply(self, generated, noise, next_sigma):
        """Euler 已走到下一时刻，保护区也要用同一份初始噪声走到该时刻。"""
        keep = torch.lerp(self.source, noise, next_sigma) if next_sigma else self.source
        return torch.where(self.editable, generated, keep)


@dataclass
class EditMask:
    index: int  # 底图在参考图列表中的下标，从 0 开始
    original: Image.Image
    area: Image.Image  # L，白色可编辑，黑色保护

    def __post_init__(self):
        if self.original.size != self.area.size:
            raise ValueError("遮罩尺寸必须与底图原始尺寸一致")
        self.area = self.area.point(lambda v: 255 if v >= 128 else 0)
        if not self.area.getbbox():
            raise ValueError("遮罩为空，请涂满需要修改的区域")

    @staticmethod
    def pad(image, size):
        """与生成后的中心裁剪完全对齐，非 32 倍数的余量用边缘像素填充。"""
        if image.size == size:
            return image
        dx, dy = size[0] - image.width, size[1] - image.height
        pads = [(dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2)]
        if image.mode == "RGBA":
            pads.append((0, 0))
        return Image.fromarray(np.pad(np.asarray(image), pads, mode="edge"))

    def prepare(self, size, source):
        w, h = size
        # 16×16 内有一个选中像素就开放该 Token，细笔画不会因缩小而消失。
        area = np.asarray(self.pad(self.area, size))
        tokens = area.reshape(h // 16, 16, w // 16, 16).any(axis=(1, 3))
        editable = torch.from_numpy(tokens.reshape(-1, 1)).to(source.device)
        return LatentMask(source, editable)

    def composite(self, generated):
        """羽化仅作用在选区内，遮罩外直接复制原图的四个通道。"""
        soft = self.area.filter(ImageFilter.GaussianBlur(1.25))
        alpha = ImageChops.darker(soft, self.area)
        return Image.composite(generated, self.original, alpha)


class OutpaintMask(EditMask):
    """扩图共用逐步采样约束。采样保护内圈，输出保护完整的原图矩形。"""

    def __init__(self, image, size, placement):
        x, y, w, h = placement
        right, bottom = x + w, y + h
        if min(x, y) < 0 or min(w, h) < 1 or right > size[0] or bottom > size[1]:
            raise ValueError("扩图时原图必须完整位于画布内")
        if (w, h) == size:
            raise ValueError("请缩小原图或增大画布，留出待扩展区域")
        # 前端将等比缩放后的宽、高分别取整，容许各半个像素的误差。
        # 极细长图片的短边至少保留一个像素。
        low = max(0 if w == 1 else (w - .5) / image.width, 0 if h == 1 else (h - .5) / image.height)
        high = min((w + .5) / image.width, (h + .5) / image.height)
        if low > high:
            raise ValueError("扩图需要保持原图宽高比")

        self.box = (x, y, right, bottom)
        # 沿四边延伸 RGBA 像素，避免底图编码在原图边缘引入纯色边框。
        tile = image.resize((w, h), Image.Resampling.LANCZOS)
        pads = ((y, size[1] - bottom), (x, size[0] - right), (0, 0))
        canvas = Image.fromarray(np.pad(np.asarray(tile), pads, mode="edge"))

        # 只在有扩展空间的边向内放开 16px。按 Token 取并集后实际约 16–31px。
        dx, dy = min(16, w // 4), min(16, h // 4)
        inner = (x + dx if x else x, y + dy if y else y,
                 right - dx if right < size[0] else right,
                 bottom - dy if bottom < size[1] else bottom)
        area = Image.new("L", size, 255)
        area.paste(0, inner)
        super().__init__(0, canvas, area)

    def reference(self):
        """模型看完整灰底布局，逐步遮罩仍使用边缘延伸的底图。"""
        width, height = inference_size(self.original.size)
        left = (width - self.original.width) // 2
        top = (height - self.original.height) // 2
        canvas = Image.new("RGBA", (width, height), (128, 128, 128, 255))
        canvas.paste(self.original.crop(self.box), (self.box[0] + left, self.box[1] + top))
        return canvas

    def composite(self, generated):
        """复用底图的边缘像素，仅在原图外侧 4px 羽化，矩形内完整恢复 RGBA。"""
        x, y, right, bottom = self.box
        alpha = Image.new("L", self.original.size)
        for d, opacity in ((4, 16), (3, 64), (2, 128), (1, 192), (0, 255)):
            alpha.paste(opacity, (x - d, y - d, right + d, bottom + d))
        generated.paste(self.original, (0, 0), alpha)
        return generated
