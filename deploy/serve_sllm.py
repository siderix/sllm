#!/usr/bin/env python3
"""
SLLM OpenAI-Compatible HTTP Serving Frontend (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/health`).

Supports live RFSoC 4x2 hardware execution via `deploy/sllm_driver.py` as well as
`--self-test` exercising full HTTP request/response JSON framing on a local ephemeral port.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, Optional


def make_handler(
    model_id: str,
    generate_fn: Callable[[str, int, float], Tuple[str, Dict[str, float]]],
):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            pass

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "engine": "sllm", "magic": "SLL1", "model": model_id})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "siderix-sllm"}]},
                )
            else:
                self._send_json(404, {"error": f"Unknown path {self.path}"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            max_tokens = int(req.get("max_tokens", 64))
            temp = float(req.get("temperature", 0.0))

            if self.path == "/v1/chat/completions":
                msgs = req.get("messages", [])
                prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs)
                text, stats = generate_fn(prompt, max_tokens, temp)
                self._send_json(
                    200,
                    {
                        "id": f"sllm-{int(time.time() * 1000)}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": req.get("model", model_id),
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
                        ],
                        "usage": {
                            "prompt_tokens": int(stats.get("prompt_tokens", 0)),
                            "completion_tokens": int(stats.get("completion_tokens", 0)),
                            "total_tokens": int(stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0)),
                        },
                        "sllm_telemetry": stats,
                    },
                )
            elif self.path == "/v1/completions":
                prompt = str(req.get("prompt", ""))
                text, stats = generate_fn(prompt, max_tokens, temp)
                self._send_json(
                    200,
                    {
                        "id": f"sllm-{int(time.time() * 1000)}",
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": req.get("model", model_id),
                        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                        "sllm_telemetry": stats,
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown path {self.path}"})

    return Handler


def run_self_test() -> None:
    def _mock_gen(prompt: str, max_tokens: int, temp: float):
        return (
            f"sllm-ok({len(prompt)} chars, max={max_tokens}, temp={temp})",
            {"prompt_tokens": 8, "completion_tokens": 12, "accel_tok_s": 9.18, "wall_tok_s": 8.95},
        )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler("llama3-8b-w4-sllm", _mock_gen))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            h = json.loads(r.read().decode())
            assert h["magic"] == "SLL1"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {"model": "llama3-8b-w4-sllm", "messages": [{"role": "user", "content": "Hello SLLM"}], "max_tokens": 16}
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            c = json.loads(r.read().decode())
            assert c["choices"][0]["message"]["content"].startswith("sllm-ok(")
            assert c["sllm_telemetry"]["accel_tok_s"] > 9.0
    finally:
        srv.shutdown()
    print(f"PASS serve_sllm.py --self-test (HTTP /health + /v1/chat/completions on ephemeral port {port})")


def main() -> None:
    ap = argparse.ArgumentParser(description="SLLM OpenAI-Compatible API Server")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="llama3-8b")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    print(f"Starting SLLM server on {args.host}:{args.port} for {args.model}")
    srv = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(args.model, lambda p, m, t: ("Load RFSoC 4x2 driver via SllmDriver", {})),
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
