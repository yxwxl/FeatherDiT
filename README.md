# FeatherDiT · 面向 Qwen-Image 2.1 Turbo 的极低显存 CUDA 推理框架

**17.3 GB 的模型权重，在 RTX 4060 笔记本上也能直接生成 4K 图像。** 实测 3840 × 2176 文生图，PyTorch 峰值显存分配仅 **2.31 GiB**。在 RTX 4090 上，使用全注意力生成一张 4K 图约需 **39 秒**，带参考图约 **42 秒**。

在浏览器里就能用 **Qwen-Image 2.1 Turbo** 文生图、合成多张参考图、涂鸦引导或遮罩重绘。也可通过本地 HTTP 接口接入自己的工作流。

[快速开始](#快速开始) · [RTX 4060 实机演示](#rtx-4060-实机演示) · [RTX 4090 速度](#rtx-4090-全注意力生成速度) · [RTX 4060 显存](#rtx-4060-laptop-文生图显存占用)

## RTX 4060 实机演示

### 双图合成 · 夏日抱猫

输入 `@` 选择参考图，告诉模型从哪张图提取主体、保留哪张图的场景。

> 以 **图片 2** 的夏日草地为底图，把 **图片 1** 中的橘白小猫放进白裙少女怀里。让少女自然地用双臂托住小猫，低头微笑。

<table>
  <tr>
    <th width="30%">参考图 1 和 2</th>
    <th width="70%">合成结果 · 1365 × 768</th>
  </tr>
  <tr>
    <td valign="middle">
      <img src="frontCode/examples/window.png" alt="图片 1，窗台上的橘白小猫" width="100%"><br>
      <img src="frontCode/examples/meadow.png" alt="图片 2，坐在草地上仰望天空的白裙少女" width="100%">
    </td>
    <td valign="middle">
      <img src="docs/demo/multi-image-result.png" alt="RTX 4060 双图合成，少女低头抱着橘白小猫，背景保留蓝天、远山与草地" width="100%">
    </td>
  </tr>
</table>

**17.29 秒 · 峰值 2942 MiB**。在作品栏对「夏日抱猫」点击「一键参考」，再选择 768p、16:9，即可使用图中的设置。

<details>
<summary>查看完整提示词和双图引用方式</summary>

![提示词中先引用图片 2 指定场景，再引用图片 1 指定小猫](docs/demo/multi-image-prompt.png)

</details>

### 强制遮罩 · 把白裙换成蓝裙

点击参考图，选择「涂鸦 / 遮罩」→「强制遮罩」，涂满要修改的衣裙。绿色是选区预览，生成后选区外保留原图像素。

> **图片 1** 女孩的衣服换成滨海蓝色连衣裙。

![强制遮罩编辑器，绿色选区覆盖白色连衣裙](docs/demo/mask-selection.png)

**1536 × 1024 · 19.39 秒 · 峰值 2104 MiB**。下图作品栏左侧是换色结果。

![作品 02，少女换上蓝色连衣裙，保留原来的姿势和草地背景](docs/demo/mask-result.png)

两组演示均取自 RTX 4060 的作品栏。耗时从浏览器发出请求计至收到结果，显存取各推理阶段中最高的 PyTorch 张量分配量。

## RTX 4090 全注意力生成速度

| 768p 文生图 | 1080p 文生图 | 2K 文生图 | 4K 文生图 | 4K 带参考图 |
| ---: | ---: | ---: | ---: | ---: |
| **3 秒** | **6 秒** | **12 秒** | **39 秒** | **42 秒** |

以上为实测约值。即使在 4K 分辨率下，DiT 仍使用全注意力，每个目标图像 Token 都能关注整幅画面。

## RTX 4060 Laptop 文生图显存占用

约 17.3 GB 权重常驻系统内存，GPU 计算当前层的同时预取下一层。手写 CUDA 算子结合 INT8 量化、DiT 条件 KV 缓存和 VAE 分块解码，进一步降低显存开销。

| 推理尺寸 | 服务端耗时 | PyTorch 峰值显存分配 |
| --- | ---: | ---: |
| 1920 × 1088 | 21.71 秒 | **1.09 GiB** |
| 3840 × 2176 | 153.71 秒 | **2.31 GiB** |

这两次文生图使用 431 个条件 Token、8 步采样。耗时包含 PNG 编码，不含首次加载。峰值分配仅统计 PyTorch 张量，整卡还需容纳 CUDA 上下文、显存缓存及其他程序。多图和长提示词会增加开销。

## 快速开始

- Windows x64 或 Linux x86-64，Python 3.10+，NVIDIA RTX 30 / 40 / 50 系列。建议 32 GB 内存、8 GB 显存。
- 先安装 [CUDA 版 PyTorch](https://pytorch.org/get-started/locally/)。Windows 随附三套预编译库。Linux 首次编译需 CUDA Toolkit 和 G++，详见 [编译说明](compute/prebuilt/README.md)。

在项目根目录运行

```bash
python -m pip install -r requirements.txt
python index.py
```

首次启动输入 `yes` 下载缺失的模型。加载完成后打开 [本地页面](http://127.0.0.1:5000/)，点击示例的“一键参考”即可开始。上传多张图片后，在提示词中输入 `@` 选择图片。点击参考图可涂鸦或设置遮罩。

<details>
<summary>查看创作界面和参考图菜单</summary>

![创作界面，作品栏内置文生图、强制遮罩和多图合成三个示例](docs/demo/studio.png)

![点击参考图缩略图，可引用、替换图片或打开涂鸦和遮罩编辑器](docs/demo/reference-menu.png)

</details>

模型路径、参考图像素上限、锁页模式和端口均在 [main.json](main.json) 中设置。若锁页失败，可将 `pinning.mode` 改为 `grouped`。按 `F12` 查看各阶段耗时和显存。

**远程访问**　在服务器设置 `server.open_browser` 为 `false`。保留默认监听地址，在本机运行 `ssh -N -L 15000:127.0.0.1:5000 user@server`，然后打开 [本机转发页面](http://127.0.0.1:15000/)。服务无登录鉴权，请勿直接开放公网端口。

## 许可

本项目为独立实现，自有代码采用 [MIT 许可证](LICENSE)。权重由 [Comfy-Org](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) 提供，另行下载。[Qwen 官方许可](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE) 将模型用途限定为非商业研究与评估，商用需另行获得授权。
