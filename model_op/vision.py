"""Qwen3-VL 视觉计算。定义权重顺序，每个请求单独保存视觉特征。"""

import torch
import torch.nn.functional as F
from PIL import Image

from compute import ops
from compute.qwen_vl.ops import QwenOps


PATCH, MERGE = 16, 2
WIDTH, HEAD_DIM = 1152, 72
PATCH_NAME = "model.visual.patch_embed"
POS_NAME = "model.visual.pos_embed"
MERGER = "model.visual.merger"


# ---------- 权重预处理与前向顺序 ----------

def packing_plan(layers):
    """仅量化视觉 Transformer 的四个投影，保留 Patch 和 Merger 的精度。"""
    projections = ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")
    for name in layers:
        if name.startswith("model.visual.blocks."):
            yield name, projections, ops.pack_weight


def layer_names(config):
    """DeepStack 在指定视觉块后立即提取，主干隐藏状态继续送入下一块。"""
    names = [PATCH_NAME, POS_NAME]
    indexes = config["deepstack_visual_indexes"]
    for i in range(config["depth"]):
        names.append(f"model.visual.blocks.{i}")
        if i in indexes:
            names.append(f"model.visual.deepstack_merger_list.{indexes.index(i)}")
    names.append(MERGER)
    return names


# ---------- 对齐视觉与 VAE 输入 ----------

def reference_image(image, span):
    # 与 Qwen 共用网格位置，VAE 读取保留透明度的独立副本。
    step = PATCH * MERGE
    size = (span.cols * step, span.rows * step)
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    if image.size != size:
        image = image.resize(size, Image.Resampling.BICUBIC)
    return image


def image_grid(image):
    """返回合并后的行列数。只调整视觉副本，原始 RGBA 留给 VAE。"""
    step = PATCH * MERGE
    return max(1, round(image.height / step)), max(1, round(image.width / step))


def _pixels(image, grid, device):
    rows, cols = grid
    width, height = cols * PATCH * MERGE, rows * PATCH * MERGE
    # 视觉模型仅接受三个通道。透明区域合成到白底，避免读取透明像素内的隐藏颜色。
    rgba = image.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    if rgb.size != (width, height):
        rgb = rgb.resize((width, height), Image.Resampling.BICUBIC)
    data = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
    return data.view(height, width, 3).to(device)


# ---------- 视觉计算 ----------

def _patch(rgb, weight, bias):
    h, w = rgb.shape[0] // PATCH, rgb.shape[1] // PATCH
    x = rgb.float().div_(127.5).sub_(1).to(torch.bfloat16)
    # 静态图复制为两帧，按 [C,T,H,W] 展平，直接复用 BF16 投影。
    x = x.view(h, PATCH, w, PATCH, 3).permute(0, 2, 4, 1, 3)
    x = x.unsqueeze(3).expand(h, w, 3, 2, PATCH, PATCH).reshape(h * w, -1)
    return ops.bf16_linear(x, weight.flatten(1), bias)


def _position(x, weight, grid):
    rows, cols = grid
    h, w = rows * MERGE, cols * MERGE
    pos = weight.float().T.reshape(1, WIDTH, 48, 48)
    pos = F.interpolate(pos, (h, w), mode="bilinear", align_corners=True)
    # 同一 2×2 区域的四个 patch 相邻，Merger 后直接对应文本中的行优先顺序。
    order = torch.arange(h * w, device=x.device).view(rows, MERGE, cols, MERGE)
    order = order.transpose(1, 2).reshape(-1)
    hidden = (x + pos.flatten(2)[0].T.to(x.dtype))[order]
    coords = torch.stack((order // w, order % w), dim=1).float()
    freq = 10000.0 ** (-torch.arange(HEAD_DIM // 4, device=x.device).float() / (HEAD_DIM // 4))
    angles = (coords.unsqueeze(-1) * freq).flatten(1)
    return hidden, (angles.cos(), angles.sin())


def _block(x, rope, params, kernels):
    """输入量化、INT8 投影和残差均走已有融合算子。"""
    def project(value, name, norm=None, *, gelu=False, skip=None):
        affine = (params[norm + ".weight"], params[norm + ".bias"]) if norm else ()
        left = ops.fused_input(value, *affine, gelu=gelu)
        right = params[name + ".weight"], params[name + ".weight_scale"]
        return ops.fused_project(left, right, params[name + ".bias"], skip)

    qkv = project(x, "attn.qkv", "norm1")
    attention = kernels.vision_attention(qkv, rope)
    del qkv
    mid = project(attention, "attn.proj", skip=x)
    del attention
    fc1 = project(mid, "mlp.linear_fc1", "norm2")
    return project(fc1, "mlp.linear_fc2", gelu=True, skip=mid)


def _merge(x, params, *, deep):
    """DeepStack 先拼接再归一化，最终输出先归一化再拼接。"""
    width = WIDTH * MERGE**2
    z = x.view(-1, width) if deep else x
    z = ops.layer_norm(z, params["norm.weight"], params["norm.bias"], eps=1e-6)
    z = ops.bf16_linear(z.view(-1, width), params["linear_fc1.weight"], params["linear_fc1.bias"])
    return ops.bf16_linear(ops.gelu(z), params["linear_fc2.weight"], params["linear_fc2.bias"])


class Vision:
    def __init__(self, images, grids, config, kernels: QwenOps, device):
        if (config["hidden_size"], config["num_heads"], config["intermediate_size"],
                config["patch_size"], config["spatial_merge_size"], config["temporal_patch_size"],
                config["num_position_embeddings"]) != (WIDTH, 16, 4304, PATCH, MERGE, 2, 2304):
            raise ValueError("视觉配置与当前 Qwen3-VL CUDA 算子不匹配")
        self.kernels = kernels
        self.grids = grids
        self.hidden = [_pixels(im, grid, device) for im, grid in zip(images, grids, strict=True)]
        self.rope = []
        self.deepstack = []

    def forward_group(self, layer, name):
        """一组权重只上传一次。各图独立计算注意力，离开本组后不保留权重视图。"""
        prefix = name + "."
        params = {key[len(prefix):]: layer[key] for key in layer.tensors}
        if name == PATCH_NAME:
            for i, rgb in enumerate(self.hidden):
                self.hidden[i] = _patch(rgb, params["proj.weight"], params["proj.bias"])
        elif name == POS_NAME:
            for i, x in enumerate(self.hidden):
                self.hidden[i], rope = _position(x, params["weight"], self.grids[i])
                self.rope.append(rope)
        elif name.startswith("model.visual.blocks."):
            for i, x in enumerate(self.hidden):
                self.hidden[i] = _block(x, self.rope[i], params, self.kernels)
        elif name.startswith("model.visual.deepstack_merger_list."):
            self.deepstack.append([_merge(x, params, deep=True) for x in self.hidden])
        elif name == MERGER:
            self.hidden = [_merge(x, params, deep=False) for x in self.hidden]
            self.rope.clear()
        else:
            raise ValueError(f"未知视觉权重组 {name}")
