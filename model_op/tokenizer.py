"""单条纯文本或图文提示词。视觉占位符按 2×2 合并后的网格展开。"""

import json
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import torch
from tokenizers import Tokenizer


# 独立脚本沿用项目默认目录。服务传入 main.json 中权重文件所在的目录。
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "model" / "qwen-vl"
SYSTEM = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
USER = SYSTEM + "<|im_start|>user\n"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


@dataclass(frozen=True)
class ImageSpan:
    start: int
    rows: int
    cols: int

    @property
    def end(self):
        return self.start + self.rows * self.cols


@dataclass(frozen=True)
class TextInputs:
    input_ids: torch.Tensor       # 完整序列，含图像占位符
    drop_prefix: int
    spans: tuple[ImageSpan, ...] = ()

    def text_ids(self):
        """只为真实文本和边界标记取 Embedding，避免重复上传 image_pad。"""
        if not self.spans:
            return self.input_ids
        parts, cursor = [], 0
        for span in self.spans:
            parts.append(self.input_ids[cursor:span.start])
            cursor = span.end
        return torch.cat([*parts, self.input_ids[cursor:]])

    def positions(self):
        """三轴位置 [T,H,W]。每张静态图占用 max(rows, cols) 个位置编号。"""
        pos = torch.empty((3, self.input_ids.numel()), dtype=torch.long, device="cpu")
        cursor = base = 0
        for span in self.spans:
            length = span.start - cursor
            pos[:, cursor:span.start] = torch.arange(base, base + length)
            base += length
            grid = pos[:, span.start:span.end]
            flat = torch.arange(span.rows * span.cols)
            grid[0] = base
            grid[1] = base + flat // span.cols
            grid[2] = base + flat % span.cols
            cursor = span.end
            base += max(span.rows, span.cols)
        pos[:, cursor:] = torch.arange(base, base + self.input_ids.numel() - cursor)
        return pos


@lru_cache
def model_config(folder: Path = DEFAULT_DIR):
    return json.loads((folder / "config.json").read_text(encoding="utf-8"))


@lru_cache
def _load(folder):
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    # 模板已包含特殊标记。关闭自动补齐和截断，保证图像位置与文本长度一致。
    if hasattr(tokenizer, "compile"):
        # tokenizers 1.x 将配置与编码分开。每个模型目录只编译一次分词器。
        encode = partial(tokenizer.compile().encode, add_special_tokens=False,
                         padding=None, truncation=None)
    else:
        # tokenizers 0.x 在分词器实例上设置。
        tokenizer.no_padding()
        tokenizer.no_truncation()
        encode = partial(tokenizer.encode, add_special_tokens=False)

    prefix = len(encode(SYSTEM).ids)
    return encode, prefix, model_config(folder)["text_config"]["max_position_embeddings"]


def prepare(prompt: str, grids=(), *, folder: Path = DEFAULT_DIR) -> TextInputs:
    """按上传顺序插入图片，再接提示词。纯文本保持原来的单次分词。"""
    if not isinstance(prompt, str):
        raise TypeError("提示词必须是字符串")
    encode, prefix, limit = _load(folder)
    tail = (prompt or " ") + SUFFIX
    spans = []
    if not grids:
        ids = encode(USER + tail).ids
    else:
        config = model_config(folder)
        ids = []
        for number, (rows, cols) in enumerate(grids, 1):
            # 多图编号与前端 @ 引用共用上传顺序。编号属于文本，不计入视觉占位区间。
            header = USER if number == 1 else " "
            if len(grids) > 1:
                header += f"<image{number}>"
            ids.extend(encode(header).ids)
            if min(rows, cols) <= 0 or len(ids) + rows * cols + 2 > limit:
                raise ValueError("图片网格无效或图像 Token 总数超过模型上限")
            ids.append(config["vision_start_token_id"])
            spans.append(ImageSpan(len(ids), rows, cols))
            ids.extend([config["image_token_id"]] * (rows * cols))
            ids.append(config["vision_end_token_id"])
        ids.extend(encode(tail).ids)
    if len(ids) > limit:
        raise ValueError(f"模板、图片和提示词共 {len(ids)} 个 Token，超过模型上限 {limit}")
    return TextInputs(torch.tensor(ids, dtype=torch.long, device="cpu"), prefix, tuple(spans))
