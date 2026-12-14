#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Máy chủ web cục bộ cho ứng dụng chấm điểm mù bởi người thật (RQ4 Human Calibration).

Cách chạy:
    python3 src/eval/app.py --port 8510
    python3 src/eval/app.py --sheets-dir outputs/calibration/sheets --host 0.0.0.0 --port 8510
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Type
from urllib.parse import unquote, urlparse

SRC_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval.server.sheet_service import BlindSheetService

WEB_DIR = Path(__file__).resolve().parent / "web"
DEFAULT_SHEETS_DIR = ROOT_DIR / "outputs" / "calibration" / "sheets"


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_handler(service: BlindSheetService) -> Type[BaseHTTPRequestHandler]:
    class EvalHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_json(self, status: int, data: object) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, status: int, content_type: str, raw: bytes, download_name: str = "") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            self.wfile.write(raw)

        def _serve_static(self, rel_path: str) -> None:
            cleaned = "index.html" if rel_path in ("", "/") else rel_path.lstrip("/")
            target = (WEB_DIR / cleaned).resolve()
            if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy tài nguyên tĩnh."})
                return
            ctype, _ = mimetypes.guess_type(str(target))
            if not ctype:
                ctype = "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype = f"{ctype}; charset=utf-8"
            self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes())

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return

            if path == "/api/annotators":
                self._send_json(HTTPStatus.OK, {"sheets": service.list_sheets()})
                return

            if path == "/api/rubric":
                self._send_json(HTTPStatus.OK, {"markdown": service.read_rubric()})
                return

            if path.startswith("/api/sheet/"):
                rest = unquote(path[len("/api/sheet/") :])
                try:
                    if rest.endswith("/download"):
                        name = rest[: -len("/download")]
                        raw = service.read_csv_bytes(name)
                        self._send_bytes(HTTPStatus.OK, "text/csv; charset=utf-8", raw, download_name=name)
                    else:
                        self._send_json(HTTPStatus.OK, service.get_sheet(rest))
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return

            self._serve_static(path)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path.startswith("/api/sheet/") and path.endswith("/save"):
                name = unquote(path[len("/api/sheet/") : -len("/save")])
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 262_144:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Kích thước dữ liệu không hợp lệ."})
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ValueError("Dữ liệu gửi lên phải là đối tượng JSON.")
                    res = service.save_item_grade(name, body)
                    self._send_json(HTTPStatus.OK, res)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except (FileNotFoundError, KeyError) as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Đường dẫn API không tồn tại."})

    return EvalHTTPHandler


def build_server(sheets_dir: Path, host: str = "127.0.0.1", port: int = 8510) -> ReusableThreadingHTTPServer:
    service = BlindSheetService(sheets_dir=sheets_dir)
    return ReusableThreadingHTTPServer((host, port), create_handler(service))


def main() -> None:
    parser = argparse.ArgumentParser(description="Giao diện web chấm điểm mù RQ4 cho VietLawBERT.")
    parser.add_argument("--sheets-dir", default=str(DEFAULT_SHEETS_DIR), help="Thư mục chứa annotator_*.csv")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ lắng nghe (dùng 0.0.0.0 để mở trong LAN)")
    parser.add_argument("--port", type=int, default=8510, help="Cổng HTTP phục vụ giao diện")
    args = parser.parse_args()

    sheets_path = Path(args.sheets_dir).resolve()
    server = build_server(sheets_path, host=args.host, port=args.port)
    print(f"VietLawBERT Blind Evaluation UI đang chạy tại: http://{args.host}:{args.port}")
    print(f"Thư mục phiếu chấm: {sheets_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng máy chủ đánh giá.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
