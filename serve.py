"""Local server for the viewer. Stdlib only.

    python serve.py            # http://127.0.0.1:8000
    python serve.py --port 8080

Serves viewer/ at /, levels/ at /levels/, and a small API over runs/:

    GET /api/levels                      level files in levels/
    GET /api/runs                        runs that have an episodes.jsonl
    GET /api/runs/<run>/episodes         every episode so far, plus the byte offset read up to
    GET /api/runs/<run>/stream?from=N    server-sent events: each new episode line from byte N on
    POST /api/solve {"level": [rows]}    fewest-moves solution from the C++ solver (run `make` first)

Trainers only need to append one JSON object per line to
runs/<run>/episodes.jsonl (format in docs/SPEC.md); the viewer picks them up live.
"""

import argparse
import json
import os
import re
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
VIEWER = os.path.join(ROOT, "viewer")
LEVELS = os.path.join(ROOT, "levels")
RUNS = os.path.join(ROOT, "runs")
NAME = re.compile(r"^[\w.-]+$")

_solve_cache: dict[str, dict] = {}


def solve(rows):
    """Fewest-moves solution via the C++ solver, cached by level text."""
    text = "\n".join(rows)
    if text not in _solve_cache:
        try:
            from soko.env import solve_rows
            out = solve_rows(rows)
        except (FileNotFoundError, ImportError) as e:
            return {"status": "unavailable", "error": str(e)}
        if len(_solve_cache) > 20000:
            _solve_cache.clear()
        _solve_cache[text] = out
    return _solve_cache[text]


def read_complete_lines(path, offset):
    """Read whole lines from byte offset on. Returns (lines, new offset); a
    half-written last line is left for next time."""
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n") + 1
    lines = [ln for ln in data[:end].decode().split("\n") if ln.strip()]
    return lines, offset + end


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=VIEWER, **kw)

    def log_message(self, fmt, *args):
        if "/stream" not in self.path:
            super().log_message(fmt, *args)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def translate_path(self, path):
        p = urlparse(path).path
        if p.startswith("/levels/"):
            name = p[len("/levels/"):]
            if NAME.match(name):
                return os.path.join(LEVELS, name)
            return os.path.join(LEVELS, "__missing__")
        return super().translate_path(path)

    def do_GET(self):
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]
        if parts[:1] != ["api"]:
            return super().do_GET()
        if parts == ["api", "levels"]:
            files = sorted((f for f in os.listdir(LEVELS) if f.endswith(".txt")), key=lambda f: (f != "starter.txt", f))
            return self.send_json(files)
        if parts == ["api", "runs"]:
            runs = []
            if os.path.isdir(RUNS):
                for name in os.listdir(RUNS):
                    p = os.path.join(RUNS, name, "episodes.jsonl")
                    if NAME.match(name) and os.path.isfile(p):
                        runs.append({"name": name, "mtime": os.path.getmtime(p), "bytes": os.path.getsize(p)})
            runs.sort(key=lambda r: -r["mtime"])
            return self.send_json(runs)
        if len(parts) == 4 and parts[1] == "runs" and NAME.match(parts[2]):
            path = os.path.join(RUNS, parts[2], "episodes.jsonl")
            if not os.path.isfile(path):
                return self.send_json({"error": f"no run named {parts[2]}"}, 404)
            if parts[3] == "episodes":
                lines, offset = read_complete_lines(path, 0)
                body = ('{"offset":%d,"episodes":[%s]}' % (offset, ",".join(lines))).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parts[3] == "stream":
                offset = int(parse_qs(url.query).get("from", ["0"])[0])
                return self.stream(path, offset)
        return self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/solve":
            return self.send_json({"error": "not found"}, 404)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            rows = body["level"]
            assert isinstance(rows, list) and all(isinstance(r, str) for r in rows) and len(rows) <= 64
        except Exception:
            return self.send_json({"error": 'send {"level": [rows]}'}, 400)
        return self.send_json(solve(rows))

    def stream(self, path, offset):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        last_beat = time.time()
        try:
            while True:
                if os.path.getsize(path) < offset:
                    offset = 0  # file was truncated / restarted
                lines, offset = read_complete_lines(path, offset)
                for ln in lines:
                    self.wfile.write(f"data: {ln}\n\n".encode())
                if lines:
                    self.wfile.flush()
                if time.time() - last_beat > 15:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    last_beat = time.time()
                time.sleep(0.4)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"viewer at http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
