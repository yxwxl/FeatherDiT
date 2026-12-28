"""启动入口。加载权重、初始化推理环境，并管理本地服务的生命周期。"""

import json
import webbrowser
from pathlib import Path
from threading import Thread

from werkzeug.serving import make_server

from compute.build import initialize as initialize_cuda
from download_model import ensure_models
from flask_model import create_app
from flask_model.image_input import validate_limits
from model_op.model_loader import load_models
from model_op.model_manager import pin_target
from pipeline import Pipeline


ROOT = Path(__file__).resolve().parent


def serve(app, settings):
    """串行处理请求，避免多个任务同时使用一套权重槽。"""
    host, port = settings["host"], settings["port"]
    with make_server(host, port, app, threaded=False) as server:
        app.extensions["shutdown"] = server.shutdown
        browser_host = "127.0.0.1" if host == "0.0.0.0" else host
        url = f"http://{browser_host}:{port}/"
        print(f"服务已启动 {url}", flush=True)
        if settings.get("open_browser", True):
            Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        server.serve_forever()


def main():
    # 在加载大文件之前检查配置。三个模型的配套文件与各自的权重放在同一目录。
    config = json.loads((ROOT / "main.json").read_text(encoding="utf-8"))
    limits = config["image_limits"]
    validate_limits(limits)
    pin = config["pinning"]
    mode = pin["mode"]
    initial = pin_target(mode, pin.get("initial_group", "other"))

    # 首次启动先补齐缺失文件，用户取消时不初始化 CUDA，也不加载权重。
    if not ensure_models(config["model"], ROOT):
        raise SystemExit(1)

    folders = {name: (ROOT / path).parent for name, path in config["model"].items()}
    initialize_cuda()
    models, summary = load_models(config["model"], ROOT)
    pipeline = Pipeline(
        models, folders["dit"], qwen_dir=folders["qwen-vl"],
        vae_dir=folders["vae"], pin_mode=mode,
    )
    try:
        print(f"权重加载完成，耗时 {summary['total_load_seconds']:.3f} 秒")
        print(f"正在原地锁页，模式 {mode}，启动组 {initial} ...", flush=True)
        pinning = pipeline.manager.pin_group(initial)
        print(f"锁页完成，模型 {', '.join(pinning['models'])}，共 {pinning['groups']} 组，"
              f"{pinning['bytes'] / 2**30:.2f} GiB，耗时 {pinning['seconds']:.3f} 秒", flush=True)

        app = create_app(ROOT, pipeline, summary, limits)
        serve(app, config["server"])
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
