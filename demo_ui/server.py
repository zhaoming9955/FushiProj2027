"""只提供实验页面和推理接口，模型与数据文件留在本机。"""
import argparse
import json
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATIC = Path(__file__).resolve().parent
FILES = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
         "/app.js": ("app.js", "text/javascript"),
         "/fonts/dm-sans-latin-400-normal.woff2": ("fonts/dm-sans-latin-400-normal.woff2", "font/woff2"),
         "/fonts/bodoni-moda-latin-600-italic.woff2": ("fonts/bodoni-moda-latin-600-italic.woff2", "font/woff2")}


def integer(value, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"参数应为 {minimum} 到 {maximum} 之间的整数")
    return value


def serve(config, predict, port):
    parser = argparse.ArgumentParser(description=config["title"])
    parser.add_argument("--port", type=int, default=port)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    inference = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, body, kind="application/json", status=200):
            if kind == "application/json":
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind if kind == "font/woff2" else kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/config":
                self.respond(config)
            elif self.path in FILES:
                name, kind = FILES[self.path]
                self.respond((STATIC / name).read_bytes(), kind)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/predict":
                return self.send_error(404)
            if self.headers.get("Origin", url) != url or self.headers.get_content_type() != "application/json":
                return self.send_error(403)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 16384:
                    raise ValueError("请求长度无效")
                params = json.loads(self.rfile.read(size))
                if not isinstance(params, dict) or not isinstance(params.get("text"), str):
                    raise ValueError("请提供文本")
                text = params["text"]
                if len(text) > 1000 or (not text.strip() and config["kind"] != "play"):
                    raise ValueError("请输入 1 到 1000 个字符")
                if params.get("model") not in config["models"]:
                    raise ValueError("找不到对应的模型，请检查权重并重启页面服务")
                with inference:
                    result = predict(text, params)
            except (ValueError, NotImplementedError) as error:
                return self.respond({"error": str(error)}, status=400)
            except Exception:
                traceback.print_exc()
                return self.respond({"error": "推理失败，请检查终端报错、模型权重和训练配置。"}, status=500)
            self.respond(result)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"{config['title']}  {url}  ·  Ctrl+C 退出", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
