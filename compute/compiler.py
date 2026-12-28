"""构建当前系统的 CUDA 动态库。直接运行本文件可打包全部三种架构，无需显卡或模型。"""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
CUDA = HERE / "cuda"
SYSTEM = {"win32": "windows", "linux": "linux"}.get(sys.platform)
EXT = ".dll" if SYSTEM == "windows" else ".so"
ARCHES = (86, 89, 120)
SOURCES = [CUDA / name for name in (
    "quantize.cu", "gemm_int8.cu", "gemm_bf16.cu", "rope.cu",
    "attention.cu", "activation.cu", "norm.cu", "conv.cu",
)]
SOURCES += [HERE / name for name in (
    "vae/vae.cu", "qwen_vl/embedding.cu", "dit/conditioning.cu",
    "dit/attention.cu", "dit/attention_int8.cu",
)]


# ---------- 发布库与本地缓存共用的版本信息 ----------

def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _source_id(path):
    # Git 在 Windows 上可能自动转换换行符，检出时间和换行风格不影响缓存。
    return _digest(path.read_bytes().replace(b"\r\n", b"\n"))


class Target:
    def __init__(self, sm):
        if not SYSTEM or platform.machine().lower() not in ("amd64", "x86_64"):
            raise RuntimeError("当前发布库支持 Windows 和 Linux x86-64")
        self.arch = f"sm_{sm}"
        self.fp8 = sm >= 89
        self.units = [*SOURCES, HERE / "qwen_vl/vision.cu"] if self.fp8 else SOURCES
        self.flags = ["-O3", "-std=c++17", f"-arch={self.arch}"]
        if self.fp8:
            self.flags.append("-DCOMPUTE_FP8=1")
        self.headers = {p.name: _source_id(p) for p in sorted(CUDA.glob("*.cuh"))}
        self.sources = {p.relative_to(HERE).as_posix(): _source_id(p) for p in self.units}
        # 改变导出接口或链接约定时递增 abi。
        spec = [1, SYSTEM, self.flags, self.headers, self.sources]
        self.version = _digest(json.dumps(spec, sort_keys=True).encode())
        name = f"compute_{self.arch}{EXT}"
        self.release = HERE / "prebuilt" / SYSTEM / name
        self.cache = HERE / "build" / SYSTEM / self.arch
        self.local = self.cache / name

    def matches(self, path):
        """先检查源码版本和库文件完整性。命中发布库时无需调用系统编译器。"""
        try:
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            return (isinstance(meta, dict) and meta.get("version") == self.version
                    and meta.get("sha256") == _digest(path.read_bytes()))
        except (OSError, ValueError):
            return False


# ---------- 仅在需要编译时探测工具链 ----------

def find_nvcc(arch):
    candidates = [shutil.which("nvcc")]
    roots = [os.environ.get(k) for k in ("CUDA_HOME", "CUDA_PATH")]
    if SYSTEM == "windows":
        roots.extend(v for k, v in os.environ.items() if k.startswith("CUDA_PATH_V"))
    else:
        roots += ["/usr/local/cuda", *sorted(Path("/usr/local").glob("cuda-*"), reverse=True)]
    for root in filter(None, roots):
        candidates.append(shutil.which("nvcc", path=str(Path(root) / "bin")))

    for exe in dict.fromkeys(filter(None, candidates)):
        codes = subprocess.check_output([exe, "--list-gpu-code"], text=True)
        if arch in codes.split():
            return exe
    hint = "（RTX 50 系需要 CUDA Toolkit 12.8 或更新版本）" if arch == "sm_120" else ""
    raise RuntimeError(f"未找到支持 {arch} 的 nvcc{hint}，请安装编译工具或下载对应的预编译库")


def host_flags():
    if SYSTEM == "linux":
        compiler = shutil.which(os.environ.get("CXX", "g++"))
        if not compiler:
            raise RuntimeError("未找到 Linux C++ 编译器，请安装 g++ 或设置 CXX")
        return ["-Xcompiler", "-fPIC", "-ccbin", compiler]

    flags = ["-Xcompiler", "/utf-8"]
    if shutil.which("cl.exe"):
        return flags
    installer = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer"
    vswhere = installer / "vswhere.exe"
    if vswhere.exists():
        paths = subprocess.check_output([
            str(vswhere), "-latest", "-products", "*", "-utf8",
            "-find", r"VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe",
        ], encoding="utf-8-sig").splitlines()
        if paths:
            return flags + ["-ccbin", str(Path(sorted(paths)[-1]).parent)]
    raise RuntimeError("未找到 Visual Studio x64 C++ 编译器 cl.exe")


# ---------- 增量编译与发布 ----------

def build(target, *, release=False):
    nvcc = find_nvcc(target.arch)
    host = host_flags()
    version = subprocess.check_output([nvcc, "--version"], text=True).strip().splitlines()[-1]
    common = [nvcc, version, host, target.flags, target.headers]
    output = target.release if release else target.local
    output.parent.mkdir(parents=True, exist_ok=True)
    target.cache.mkdir(parents=True, exist_ok=True)
    print(f"编译 {SYSTEM} {target.arch} · {version}", flush=True)

    # 独立临时目录隔离链接副产物，编译中断时保留先前可用的文件。
    with TemporaryDirectory(dir=target.cache) as temp:
        work = Path(temp)
        objects = []
        for i, unit in enumerate(target.units, 1):
            name = unit.relative_to(HERE).as_posix()
            key = _digest(json.dumps([common, name, target.sources[name]]).encode())[:16]
            ext = ".obj" if SYSTEM == "windows" else ".o"
            obj = target.cache / f"{unit.parent.name}_{unit.stem}_{key}{ext}"
            if not obj.exists():
                print(f"  [{i}/{len(target.units)}] {name}", flush=True)
                subprocess.run([nvcc, *target.flags, *host, "-c", str(unit), "-o", obj.name],
                               cwd=work, check=True)
                (work / obj.name).replace(obj)
            objects.append(str(obj))

        subprocess.run([nvcc, "-shared", "--cudart=static", f"-arch={target.arch}",
                        *host, *objects, "-o", output.name], cwd=work, check=True)
        binary = work / output.name
        meta = {"version": target.version, "sha256": _digest(binary.read_bytes()), "nvcc": version}
        manifest = binary.with_suffix(".json")
        manifest.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        binary.replace(output)
        manifest.replace(output.with_suffix(".json"))
    print(f"已生成 {output}", flush=True)
    return output


if __name__ == "__main__":
    for sm in ARCHES:
        build(Target(sm), release=True)
