"""生图与示例共用的尺寸、图片引用规则，以及供 Qwen 和 VAE 使用的输入网格。"""

import re
from math import isqrt, sqrt

from PIL import Image, ImageOps

from model_op.mask import EditMask, OutpaintMask, inference_size


MIN_SIDE, MAX_SIDE, STEP = 256, 2048, 32
MAX_OUTPUT_SIDE = 4096
IMAGE_MARKER = re.compile(r"<image([0-9]*)>", re.IGNORECASE)


def resolve_images(prompt, count):
    """裸 <image> 按出现次序编号。明确指定的 <imageN> 可以重复或乱序引用。"""
    order = iter(range(1, count + 1))

    def replace(match):
        number = int(match[1]) if match[1] else next(order, 0)
        if not 1 <= number <= count:
            raise ValueError(f"找不到 {match[0]} 对应的参考图，当前共上传 {count} 张")
        return f"<image{number}>"

    # 保持模型中的图像槽按上传顺序排列，引用只作为文字指令，不重复编码图像。
    return IMAGE_MARKER.sub(replace, prompt)




def validate_limits(limits):
    for key in ("max_pixels_per_image", "max_total_pixels"):
        if not isinstance(limits.get(key), int) or limits[key] < MIN_SIDE**2:
            raise ValueError(f"image_limits.{key} 至少需要 {MIN_SIDE**2} 像素")


def _grid_size(width, height, budget):
    """先按面积等比缩放，再从不超预算的网格中选最接近理想宽高的组合。"""
    short, long = sorted((width, height))
    scale = min(max(1, MIN_SIDE / short), MAX_SIDE / long, sqrt(budget / (width * height)))
    # 极端长宽比无法同时满足两个边界，保留短边画布并对长边限幅。
    target_short = max(MIN_SIDE, short * scale)
    target_long = max(MIN_SIDE, min(long * scale, budget / MIN_SIDE))
    nearest = round(target_long / STEP) * STEP
    candidates = []
    for a in range(MIN_SIDE, min(MAX_SIDE, isqrt(budget)) + 1, STEP):
        b = min(max(a, nearest), budget // (STEP * a) * STEP)
        error = (a / target_short - 1)**2 + (b / target_long - 1)**2
        candidates.append((error, -a * b, a, b))
    _, _, a, b = min(candidates)
    return (b, a) if width >= height else (a, b)


def _resize(image, size):
    if image.size == size:
        return image
    # 原图比例不适合目标网格时补透明边，避免挤压主体。
    aspect = (image.width / image.height) / (size[0] / size[1])
    if abs(aspect - 1) > 0.05:
        return ImageOps.pad(image, size, Image.Resampling.LANCZOS, color=(0, 0, 0, 0))
    return image.resize(size, Image.Resampling.LANCZOS)


def read_mask(upload, size):
    """画板上传独立的黑白 PNG，绝不把原图透明度当作遮罩。"""
    try:
        with Image.open(upload.stream, formats=["PNG"]) as source:
            if source.size != size:
                raise ValueError("遮罩尺寸必须与输出尺寸一致")
            if "A" in source.getbands() or "transparency" in source.info:
                # 外部客户端也可以上传透明背景的白色选区，透明处始终受保护。
                rgba = source.convert("RGBA")
                area = Image.new("L", size)
                area.paste(rgba.convert("L"), mask=rgba.getchannel("A"))
                return area
            return source.convert("L")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("请上传有效的黑白 PNG 遮罩") from exc


def read_outpaint(upload, limits, size, placement):
    """扩图只检查对齐后的总像素上限，禁止缩小参考画布导致空间错位。"""
    width, height = inference_size(size)
    if width * height > limits["max_total_pixels"]:
        raise ValueError(f"扩图画布对齐后为 {width}×{height}，超过参考图总像素上限，请缩小画布")
    try:
        with Image.open(upload.stream) as source:
            image = ImageOps.exif_transpose(source).convert("RGBA")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("扩图原图无法解码或尺寸过大") from exc
    edit = OutpaintMask(image, size, placement)
    return [edit.reference()], edit


def read_images(uploads, limits, *, mask_index=None, mask=None):
    """按缩放后的像素累计预算，只有遮罩底图需要保留原始 RGBA。"""
    images, total = [], 0
    edit = None
    maximum = limits["max_total_pixels"]
    for index, upload in enumerate(uploads, 1):
        try:
            with Image.open(upload.stream) as source:
                size = _grid_size(*source.size, limits["max_pixels_per_image"])
                total += size[0] * size[1]
                if total <= maximum:
                    image = ImageOps.exif_transpose(source).convert("RGBA")
                    if image.size != source.size:
                        size = size[::-1]
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f"第 {index} 张参考图无法解码或尺寸过大") from exc
        if total > maximum:
            raise ValueError(f"加入第 {index} 张后，参考图合计 {total:,} 像素，超过上限 {maximum:,}，请减少图片。")
        if index == mask_index:
            edit = EditMask(index - 1, image, mask)
        images.append(_resize(image, size))
        del image
    return images, edit
