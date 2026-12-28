"""接收生成请求，检查参考图预算、提示词引用和输出尺寸。"""

import base64
from io import BytesIO
from time import perf_counter

from flask import Blueprint, current_app, request

from .image_input import MAX_OUTPUT_SIDE, MIN_SIDE, STEP, read_images, read_mask, read_outpaint, resolve_images


create_image_bp = Blueprint("create_image", __name__)
OUTPAINT_PROMPT = (
    "将画布外围的纯灰色区域全部替换为原场景的自然延伸，保持原图的位置、大小和内容不变。"
    "延续原有的透视、光照、色彩和风格，使整幅画面自然连贯。"
)


# ---------- 请求解析 ----------

def output_size(field: str, exact: bool, *, outpaint=False) -> int:
    value = request.form.get(field, type=int)
    if value is None:
        raise ValueError(f"{field} 必须是整数")
    if outpaint and not MIN_SIDE <= value <= MAX_OUTPUT_SIDE:
        raise ValueError(f"扩图画布宽高须在 {MIN_SIDE}–{MAX_OUTPUT_SIDE} 像素之间")
    value = max(MIN_SIDE, min(value, MAX_OUTPUT_SIDE))
    return value if exact else value // STEP * STEP


def read_inputs(uploads, size, outpaint):
    """普通图文、强制遮罩和实验性扩图统一返回参考图列表与可选的编辑约束。"""
    limits = current_app.config["IMAGE_LIMITS"]
    masks = request.files.getlist("mask")
    has_mask = masks or "mask" in request.form or "mask_index" in request.form
    if outpaint:
        if len(uploads) != 1 or has_mask:
            raise ValueError("扩图只支持一张原图，不能同时上传遮罩")
        fields = ("x", "y", "image_width", "image_height")
        placement = tuple(request.form.get(key, type=int) for key in fields)
        if None in placement:
            raise ValueError("扩图需要整数 x、y、image_width 和 image_height")
        return read_outpaint(uploads[0], limits, size, placement)

    # mask_index 与 <imageN> 共用从 1 开始的上传序号，遮罩本身不占图像槽。
    mask = index = None
    if has_mask:
        index = request.form.get("mask_index", type=int)
        if len(masks) != 1 or len(request.form.getlist("mask_index")) != 1:
            raise ValueError("强制遮罩需要一个 mask 文件和一个 mask_index")
        if index is None or not 1 <= index <= len(uploads):
            raise ValueError("mask_index 必须指向已上传的参考图")
        mask = read_mask(masks[0], size)
    return read_images(uploads, limits, mask_index=index, mask=mask)


# ---------- 图片响应 ----------

def build_result(output, prompt, images) -> dict:
    """将 PNG 文件直接编码到 JSON，客户端解码后即可保存。"""
    with BytesIO() as file:
        output.save(file, format="PNG")
        data = base64.b64encode(file.getvalue()).decode("ascii")

    return {
        "placeholder": False,
        "width": output.width,
        "height": output.height,
        "prompt": prompt,
        "input_sizes": [image.size for image in images],
        "image": {
            "filename": "output.png",
            "mime_type": "image/png",
            "base64": data,
        },
    }


@create_image_bp.post("/create_image")
def create_image():
    """multipart/form-data 可重复提交 images。旧客户端仍按 32 向下取整。"""
    try:
        outpaint = request.form.get("mode") == "outpaint"
        exact = outpaint or "mask" in request.files or request.form.get("exact_size") == "1"
        width = output_size("width", exact, outpaint=outpaint)
        height = output_size("height", exact, outpaint=outpaint)
        prompt = request.form.get("prompt", "").strip()
        if not prompt and not outpaint:
            raise ValueError("prompt 不能为空")

        uploads = request.files.getlist("images")
        prompt = resolve_images(prompt, len(uploads))
        images, edit = read_inputs(uploads, (width, height), outpaint)
    except ValueError as exc:
        return {"error": str(exc)}, 400

    pipeline = current_app.extensions["pipeline"]
    instruction = OUTPAINT_PROMPT + prompt if outpaint else prompt
    start = perf_counter()
    output, stats = pipeline.create_image(width, height, instruction, images, edit=edit)

    # 历史作品只恢复用户提示词。总耗时沿用原口径，包含 PNG 和 Base64 编码。
    begin = perf_counter()
    result = build_result(output, prompt, images)
    stats["png_ms"] = round((perf_counter() - begin) * 1000, 3)
    stats["pipeline_ms"] = round((perf_counter() - start) * 1000, 3)
    if outpaint:
        stats["outpaint"] = {"box": edit.box, "instruction": instruction}
    result["stats"] = stats
    return result
