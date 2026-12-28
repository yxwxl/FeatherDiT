"""组装本地 Flask 应用。模型和服务的生命周期由 index.py 管理。"""

import re
from threading import Thread

from flask import Flask, request

from .create_image import create_image_bp
from .example_store import ExampleStore
from .examples import examples_bp


def create_app(root, pipeline, summary, limits):
    """显式指定静态目录和原有实例目录，保留已有的用户示例库。"""
    app = Flask(__name__, static_folder=str(root / "frontCode"), static_url_path="",
                instance_path=str(root / "instance"))
    app.config["IMAGE_LIMITS"] = limits
    app.extensions["pipeline"] = pipeline
    app.extensions["example_store"] = ExampleStore(root / "instance" / "examples.sqlite3")

    app.register_blueprint(create_image_bp)
    app.register_blueprint(examples_bp)
    _register_service(app, pipeline, summary)
    _register_cors(app)
    return app


def _register_service(app, pipeline, summary):
    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    @app.get("/status")
    def status():
        return {
            **summary,
            "image_limits": app.config["IMAGE_LIMITS"],
            "pinning": pipeline.manager.pinning,
            "vram": pipeline.manager.memory_snapshot(),
            "last_cleanup": pipeline.last_cleanup,
        }

    @app.post("/exit")
    def shutdown():
        # shutdown 会等待服务循环结束，需要从另一个线程调用。
        Thread(target=app.extensions["shutdown"]).start()
        return {"status": "stopping"}


def _register_cors(app):
    """仅允许本机页面跨端口访问生图、状态和示例接口。"""
    @app.after_request
    def local_cors(response):
        if request.path in ("/create_image", "/status") or request.blueprint == "examples":
            response.vary.add("Origin")
            origin = request.headers.get("Origin", "")
            if re.fullmatch(r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?", origin):
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
                response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response
