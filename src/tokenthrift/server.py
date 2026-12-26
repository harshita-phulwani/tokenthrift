"""The HTTP face: POST /v1/chat/completions, GET /stats, GET / for a dashboard."""
from __future__ import annotations

import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files

from .gateway import BackendError, Gateway

MAX_BODY = 8 * 1024 * 1024


def make_server(gateway: Gateway, port: int = 8100, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    page = files("tokenthrift").joinpath("web/index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str = "application/json", **headers: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status: int, message: str) -> None:
            self._send(status, json.dumps({"error": {"message": message, "type": "tokenthrift_error"}}).encode())

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/stats":
                self._send(200, json.dumps(gateway.snapshot()).encode())
            elif self.path == "/v1/models":
                data = [{"id": b.name, "object": "model", "owned_by": "tokenthrift"} for b in gateway.config.backends]
                self._send(200, json.dumps({"object": "list", "data": data}).encode())
            else:
                self._error(404, "not found")

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                return self._error(404, "not found")
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 <= size <= MAX_BODY:
                    return self._error(413, "request is too large")
                body = json.loads(self.rfile.read(size))
                messages = body["messages"]
                if not (isinstance(messages, list) and messages and all(isinstance(m, dict) for m in messages)):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                return self._error(400, "expected a JSON body with a list of messages")
            # Callers with different keys never see each other's cached answers.
            user = hashlib.sha256(f"{self.headers.get('Authorization', '')}\0{body.get('user', '')}".encode()).hexdigest()
            try:
                if body.get("stream"):
                    return self._stream(body)
                response, meta = gateway.complete(body, user)
            except BackendError as exc:
                return self._error(exc.status, str(exc))
            self._send(200, json.dumps(response, ensure_ascii=False).encode(), X_Tokenthrift_Source=meta.source, X_Tokenthrift_Backend=meta.backend or "cache")

        def _stream(self, body: dict) -> None:
            backend, upstream = gateway.stream(body)
            with upstream:
                self.send_response(200)
                self.send_header("Content-Type", upstream.headers.get("Content-Type", "text/event-stream"))
                self.send_header("X-Tokenthrift-Backend", backend.name)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    while chunk := upstream.read1(65536):
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except OSError:
                    pass  # either side hung up; the headers are already sent

        def log_message(self, *args) -> None:
            pass  # prompts stay out of the logs

    return ThreadingHTTPServer((host, port), Handler)
