# CUDA 预编译库

直接运行项目根目录的 `index.py`。服务在加载模型前按显卡和系统选择动态库。匹配时只需兼容的显卡驱动和项目运行环境，无需本地编译。模型文件缺失时，启动程序仍会单独询问是否下载。

| 显卡 | 文件名（不含扩展名） | 视觉注意力 |
| --- | --- | --- |
| GeForce RTX 30 | `compute_sm_86` | BF16 |
| GeForce RTX 40 | `compute_sm_89` | INT8 QK、FP8 PV |
| GeForce RTX 50 | `compute_sm_120` | INT8 QK、FP8 PV |

Windows x64 使用 `windows/*.dll`，Linux x86-64 使用 `linux/*.so`。每份库与同名的 `.json` 一起分发，保留项目内的 CUDA 源文件。清单记录源码版本和二进制校验值。只使用来自可信来源的库。

## 本地编译

发布库缺失、版本不符或无法加载时，程序先查找 `compute/build/` 内的本机缓存，再尝试编译当前显卡需要的库。仅修改 Python 推理逻辑不会触发 CUDA 重编译。

本地编译需要支持目标架构的 NVIDIA CUDA Toolkit，Windows 还需要 Visual Studio 的 x64 C++ 工具及 Windows SDK，Linux 需要兼容的 G++。可将 `nvcc` 加入 PATH，或设置 `CUDA_HOME`、`CUDA_PATH` 指向 Toolkit 根目录。

## 维护者打包

在项目根目录执行 `python compute/compiler.py`，为当前系统生成三组库和清单。建议使用 CUDA Toolkit 12.8.1。构建过程无需 PyTorch、模型权重或对应型号的显卡。只分发 `compute/prebuilt/` 中的发布文件，跳过 `compute/build/`。

也可在 GitHub Actions 手动运行 **Build Linux CUDA libraries**。将产物 `compute-linux-x86_64` 中的三组 `.so` 和 `.json` 解压到 `compute/prebuilt/linux/`。该流程不会自动提交或发布文件。
