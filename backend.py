"""Single-command local server for Search & Found (Frontend + Backend + AI Engine).

Serves the unified web app (/ and /visualizer) from frontend/dist alongside
JSON endpoints backed by reports_store.json and the trained 5 -> 20 -> 1 AI.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse

from predict import evaluate_pair, load_engine_and_model

BASE_DIR = Path(__file__).resolve().parent
STORE_PATH = BASE_DIR / "reports_store.json"
DIST_DIR = BASE_DIR / "frontend" / "dist"

_LOCK = threading.Lock()
_ENGINE, _NET, _ = load_engine_and_model()


def load_reports() -> List[Dict[str, Any]]:
    if not STORE_PATH.exists():
        return []
    try:
        raw = json.loads(STORE_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_reports(reports: List[Dict[str, Any]]) -> None:
    STORE_PATH.write_text(json.dumps(reports, indent=2), encoding="utf-8")


def compute_pair_runs(reports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    lost_list = [r for r in reports if r.get("kind") == "lost"]
    found_list = [r for r in reports if r.get("kind") == "found"]
    runs: List[Dict[str, Any]] = []

    for lost in lost_list:
        for found in found_list:
            trace = evaluate_pair(_ENGINE, _NET, lost["sentence"], found["sentence"])
            runs.append(
                {
                    "id": f"{lost['id']}__{found['id']}",
                    "lost": lost,
                    "found": found,
                    "status": "completed",
                    **trace,
                }
            )

    runs.sort(
        key=lambda item: item["neural_trace"]["output_neuron"]["likelihood_pct"],
        reverse=True,
    )
    return runs


def build_state() -> Dict[str, Any]:
    with _LOCK:
        reports = load_reports()
        pair_runs = compute_pair_runs(reports)
    return {"reports": reports, "pair_runs": pair_runs}


class SearchFoundHandler(BaseHTTPRequestHandler):
    server_version = "SearchAndFound/1.0"

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def _serve_static(self, req_path: str) -> None:
        if not DIST_DIR.exists():
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "Frontend bundle missing. Run npm run build inside frontend/."},
            )
            return

        rel = req_path.lstrip("/")
        candidate = (DIST_DIR / rel).resolve() if rel else (DIST_DIR / "index.html")
        if not str(candidate).startswith(str(DIST_DIR.resolve())) or not candidate.is_file():
            candidate = DIST_DIR / "index.html"

        mime, _ = mimetypes.guess_type(str(candidate))
        data = candidate.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self._send_json(HTTPStatus.NO_CONTENT, {})

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return
        if path == "/api/state":
            self._send_json(HTTPStatus.OK, build_state())
            return
        self._serve_static(path)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            data = self._read_json()
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        if path == "/api/reports":
            items = data.get("items", [])
            if not isinstance(items, list) or not items:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing report items"})
                return

            now_dt = datetime.now()
            display_time = now_dt.strftime("%I:%M %p").lstrip("0")

            created: List[Dict[str, Any]] = []
            base_ms = int(time.time() * 1000)
            for idx, item in enumerate(items):
                kind = str(item.get("kind", "")).strip().lower()
                sentence = str(item.get("sentence", "")).strip()
                if kind not in {"lost", "found"} or not sentence:
                    continue
                created.append(
                    {
                        "id": f"{kind}-{base_ms}-{idx}",
                        "kind": kind,
                        "sentence": sentence,
                        "createdAt": display_time,
                    }
                )

            if not created:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No valid sentences submitted"})
                return

            with _LOCK:
                reports = load_reports()
                updated = list(reversed(created)) + reports
                save_reports(updated)
                pair_runs = compute_pair_runs(updated)

            self._send_json(HTTPStatus.OK, {"reports": updated, "pair_runs": pair_runs})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})

    def do_DELETE(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/reports":
            with _LOCK:
                save_reports([])
            self._send_json(HTTPStatus.OK, {"reports": [], "pair_runs": []})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})

    def log_message(self, format: str, *args: Any) -> None:
        return


class ExclusiveHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False


def main() -> None:
    parser = argparse.ArgumentParser(description="Search & Found unified single-command server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    httpd = ExclusiveHTTPServer((args.host, args.port), SearchFoundHandler)
    print(f"Search & Found running at http://{args.host}:{args.port}/")
    print(f"AI Visualizer interface at http://{args.host}:{args.port}/visualizer")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
