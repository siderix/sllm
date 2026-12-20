#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Minimal HTTP/1.1 keep-alive Range server for serving a single read-only binary file (`ple_embed.bin`)."""

from __future__ import annotations

import http.server
import re
import socket
import sys
from pathlib import Path


def main() -> None:
    path = Path(sys.argv[1]).resolve()
    port = int(sys.argv[2])
    size = path.stat().st_size
    fh = path.open("rb")

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_GET(self) -> None:
            rng = self.headers.get("Range", "")
            m = re.match(r"^bytes=(\d+)-(\d+)$", rng)
            if not m:
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            s, e = int(m.group(1)), int(m.group(2))
            if s > e or e >= size:
                self.send_response(416)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            n = e - s + 1
            fh.seek(s)
            data = fh.read(n)
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Range", f"bytes {s}-{e}/{size}")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt: str, *args) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", port), Handler)
    print(f"READY {port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        fh.close()


if __name__ == "__main__":
    main()
