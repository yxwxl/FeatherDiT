"""本地示例库。图片、笔迹和设置随示例一起保存，接口不调用生成模型。"""

import json
import math
from io import BytesIO
from uuid import uuid4

from flask import Blueprint, Response, current_app, request
from PIL import Image

from .example_store import ExampleStore
from .image_input import MAX_OUTPUT_SIDE, MIN_SIDE, resolve_images


examples_bp = Blueprint("examples", __name__, url_prefix="/api/examples")


def _store() -> ExampleStore:
    return current_app.extensions["example_store"]


# ---------- 查询与下载 ----------

@examples_bp.get("")
def list_examples():
    return {"examples": _store().list_items()}


@examples_bp.get("/<key>")
def get_example(key):
    item = _store().get(key)
    if item is None:
        return {"error": "示例已移除"}, 404
    return item


@examples_bp.get("/<key>/<int:slot>")
def asset(key, slot):
    row = _store().asset(key, slot)
    if not row:
        return {"error": "示例图片不存在"}, 404
    return Response(row[1], mimetype=row[0], headers={"X-Content-Type-Options": "nosniff"})


# ---------- 上传素材和笔迹 ----------

def read_asset(upload):
    data = upload.read()
    try:
        with Image.open(BytesIO(data)) as image:
            mime = Image.MIME.get(image.format)
            if not mime or not mime.startswith("image/"):
                raise ValueError("无法识别图片类型")
            size = image.size[::-1] if image.getexif().get(274) in (5, 6, 7, 8) else image.size
        with Image.open(BytesIO(data)) as check:
            check.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("无法保存损坏的示例图片") from exc
    return mime, data, size


def valid_lines(lines):
    """每条笔迹需要颜色、正数宽度和至少一个有效坐标。"""
    def number(value):
        return type(value) in (int, float) and math.isfinite(value)

    if not isinstance(lines, list):
        return False
    for line in lines:
        if not isinstance(line, dict) or not isinstance(line.get("color"), str):
            return False
        if not number(line.get("width")) or line["width"] <= 0:
            return False
        points = line.get("points")
        if not isinstance(points, list) or not points:
            return False
        for point in points:
            if not isinstance(point, dict) or not number(point.get("x")) or not number(point.get("y")):
                return False
    return True


def _read_assets(key, uploads, size):
    """原图与笔迹按上传顺序配对。封面使用编号 0，参考图从 1 开始。"""
    # 长笔迹作为独立 JSON 文件上传，避免普通表单字段的长度限制。
    edits = json.load(request.files["edits"]) if "edits" in request.files else [{} for _ in uploads]
    if not isinstance(edits, list) or len(edits) != len(uploads):
        raise ValueError("笔迹与参考图数量不一致")

    refs, assets = [], []
    has_mask = False
    for slot, (upload, edit) in enumerate(zip(uploads, edits), 1):
        if not isinstance(edit, dict) or not valid_lines(edit.get("lines", [])):
            raise ValueError("画笔数据无效")

        mime, data, original_size = read_asset(upload)
        masked = bool(edit.get("masked"))
        if masked and (has_mask or not edit.get("lines") or original_size != size):
            raise ValueError("遮罩需要一张与输出尺寸一致的底图及有效笔迹")
        has_mask |= masked

        refs.append({"url": f"/api/examples/{key}/{slot}", "name": upload.filename,
                     "masked": masked, "lines": edit.get("lines", [])})
        assets.append((key, slot, mime, data))

    url = refs[0]["url"] if refs else None
    if "cover" in request.files:
        mime, data, _ = read_asset(request.files["cover"])
        assets.append((key, 0, mime, data))
        url = f"/api/examples/{key}/0"
    return refs, assets, url


def _kind(refs):
    if any(ref["masked"] for ref in refs):
        return "强制遮罩"
    if any(ref["lines"] for ref in refs):
        return "涂鸦编辑"
    if len(refs) > 1:
        return "多图合成"
    return "图生图" if refs else "文生图"


# ---------- 新增与删除 ----------

@examples_bp.post("")
def add_example():
    key = uuid4().hex
    title = request.form.get("title", "").strip()
    prompt = request.form.get("prompt", "").strip()
    size = tuple(request.form.get(field, type=int) for field in ("width", "height"))
    uploads = request.files.getlist("images")
    if not title or not prompt or any(n is None or not MIN_SIDE <= n <= MAX_OUTPUT_SIDE for n in size):
        return {"error": "请填写示例名称、提示词和有效画幅"}, 400

    try:
        prompt = resolve_images(prompt, len(uploads))
        refs, assets, url = _read_assets(key, uploads, size)
    except (ValueError, OverflowError, SyntaxError) as exc:
        return {"error": str(exc)}, 400

    item = dict(id=key, title=title, prompt=prompt, width=size[0], height=size[1],
                preset=request.form.get("preset", 0, type=int), ratio=request.form.get("ratio", ""),
                kind=_kind(refs), url=url)
    _store().add(item, refs, assets)
    return item, 201


@examples_bp.delete("/<key>")
def remove_example(key):
    if not _store().remove(key):
        return {"error": "示例已移除"}, 404
    return "", 204
