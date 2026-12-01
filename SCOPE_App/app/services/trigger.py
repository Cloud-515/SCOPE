"""本地 HTTP 触发服务：PLC / 边缘盒 / 上位机均可调用。

端点::

    GET  /status
    POST /cycle/start
    POST /cycle/end

token 非空时需带 ``X-Scope-Token`` 请求头，或 ``?token=...``。
服务只监听配置的地址，默认 127.0.0.1，避免无意暴露到车间网络。
"""
from __future__ import annotations

import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


class TriggerServer:
    def __init__(self, host: str, port: int, token: str,
                 on_start, on_end, status) -> None:
        self.host = str(host or "127.0.0.1")
        self.port = int(port or 8765)
        self.token = str(token or "")
        self.on_start = on_start
        self.on_end = on_end
        self.status = status
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.error = ""

    def start(self) -> tuple[bool, str]:
        if self._httpd is not None:
            return True, "已启动"
        handler = self._handler()
        try:
            httpd = ThreadingHTTPServer((self.host, self.port), handler)
        except OSError as exc:
            self.error = f"HTTP 触发服务启动失败：{exc}"
            return False, self.error
        httpd.daemon_threads = True
        self._httpd = httpd
        self._thread = threading.Thread(
            target=httpd.serve_forever, name="scope-trigger-http", daemon=True)
        self._thread.start()
        warn = ""
        if self.host not in ("127.0.0.1", "localhost", "::1") and not self.token:
            warn = "（警告：监听非本机地址且未设置 token，建议配置 http_token）"
        return True, f"HTTP 触发已监听 {self.host}:{self.port}{warn}"

    def stop(self) -> None:
        httpd, self._httpd = self._httpd, None
        if httpd is not None:
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception:
                pass
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)

    def _handler(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format, *_args):       # 不往控制台打日志
                pass

            def _send(self, code: int, data: dict) -> None:
                raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except OSError:
                    pass

            def _allowed(self, query: dict,
                         allow_query_token: bool = False) -> bool:
                if not owner.token:
                    return True
                supplied = self.headers.get("X-Scope-Token") or ""
                if not supplied and allow_query_token:
                    supplied = (query.get("token") or [""])[0]
                return hmac.compare_digest(str(supplied), owner.token)

            def _handle(self, method: str) -> None:
                parsed = urlparse(self.path)
                query = parse_qs(parsed.query)
                path = parsed.path.rstrip("/") or "/"
                # 浏览器跨站表单会带 Origin/Referer；PLC/边缘盒不会。
                # 直接拒绝，避免任意网页 POST /cycle/end 停掉生产。
                if method != "GET" and (self.headers.get("Origin")
                                        or self.headers.get("Referer")):
                    self._send(403, {"ok": False,
                                     "error": "浏览器跨站请求已拒绝"})
                    return
                allow_query = (method == "GET" and path == "/status")
                if not self._allowed(query, allow_query):
                    self._send(403, {"ok": False, "error": "token 不正确"})
                    return
                if path == "/status":
                    try:
                        state = owner.status() or {}
                    except Exception as exc:
                        self._send(500, {"ok": False, "error": str(exc)})
                        return
                    self._send(200, {"ok": True, "data": state})
                    return
                if path in ("/cycle/start", "/trigger/start"):
                    if method != "POST":
                        self._send(405, {"ok": False, "error": "请用 POST"})
                        return
                    try:
                        ok, message = owner.on_start()
                    except Exception as exc:
                        ok, message = False, str(exc)
                    self._send(200 if ok else 409,
                               {"ok": bool(ok), "message": message})
                    return
                if path in ("/cycle/end", "/trigger/end"):
                    if method != "POST":
                        self._send(405, {"ok": False, "error": "请用 POST"})
                        return
                    try:
                        ok, message = owner.on_end()
                    except Exception as exc:
                        ok, message = False, str(exc)
                    self._send(200 if ok else 409,
                               {"ok": bool(ok), "message": message})
                    return
                self._send(404, {"ok": False, "error": "未知端点"})

            def do_GET(self):                            # noqa: N802
                self._handle("GET")

            def do_POST(self):                           # noqa: N802
                # 读掉请求体，避免 keep-alive 连接残留
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if 0 < length <= 65536:
                        self.rfile.read(length)
                except Exception:
                    pass
                self._handle("POST")

        return Handler
