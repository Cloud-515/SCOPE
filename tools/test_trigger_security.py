"""HTTP 触发安全回归：浏览器 Origin 拒绝、token 只认头、RTSP 脱敏。"""
from __future__ import annotations

import sys
import socket
import time
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))

from scope.runtime import redact_url  # noqa: E402
from app.services.trigger import TriggerServer  # noqa: E402


def free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def request(port: int, method: str, path: str, headers: dict | None = None):
    conn = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, body
    finally:
        conn.close()


def server(token: str = "") -> TriggerServer:
    port = free_port()
    srv = TriggerServer("127.0.0.1", port, token,
                        on_start=lambda: (True, "ok"),
                        on_end=lambda: (True, "ok"),
                        status=lambda: {"armed": False})
    ok, msg = srv.start()
    assert ok, msg
    time.sleep(0.15)
    return srv


def main() -> int:
    srv = server()
    try:
        status, _ = request(srv.port, "POST", "/cycle/start",
                            {"Origin": "http://evil.example"})
        assert status == 403, status
        status, _ = request(srv.port, "POST", "/cycle/start",
                            {"Referer": "http://evil.example/x"})
        assert status == 403, status
        status, _ = request(srv.port, "POST", "/cycle/start")
        assert status == 200, status
        print("  Origin/Referer rejected, PLC POST allowed")
    finally:
        srv.stop()

    srv = server("secret")
    try:
        status, _ = request(srv.port, "POST", "/cycle/start")
        assert status == 403, status
        status, _ = request(srv.port, "POST", "/cycle/start?token=secret")
        assert status == 403, status
        status, _ = request(srv.port, "POST", "/cycle/start",
                            {"X-Scope-Token": "secret"})
        assert status == 200, status
        status, _ = request(srv.port, "GET", "/status?token=secret")
        assert status == 200, status
        print("  token header only for POST, query token only for status")
    finally:
        srv.stop()

    assert redact_url("rtsp://user:pass@1.2.3.4/live") == \
        "rtsp://***@1.2.3.4/live"
    assert "***" in redact_url("rtsp://h/live?token=abc&x=1")
    assert "pass" not in redact_url("rtsp://u:pass@h/live")
    print("  RTSP credentials redacted")
    print("test_trigger_security OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
