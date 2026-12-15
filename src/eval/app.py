#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Máy chủ web cục bộ cho giao diện đánh giá câu trả lời pháp lý tự động.

Hỗ trợ đăng nhập riêng bằng 5 mã truy cập độc lập (in danh sách mã khi khởi chạy)
và tùy chọn chuyển tiếp bản sao kết quả lên Google Sheets qua Webhook.

Cách chạy:
    python3 src/eval/app.py --port 8510
    python3 src/eval/app.py --host 0.0.0.0 --port 8510 --webhook-url https://script.google.com/macros/s/.../exec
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
from urllib.parse import parse_qs, urlparse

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


def create_handler(service: BlindSheetService, webhook_url: str = "") -> Type[BaseHTTPRequestHandler]:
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

        def _send_bytes(self, status: int, content_type: str, raw: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _serve_static(self, rel_path: str) -> None:
            cleaned = "index.html" if rel_path in ("", "/") else rel_path.lstrip("/")
            target = (WEB_DIR / cleaned).resolve()
            if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy trang yêu cầu."})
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

            if path == "/api/config":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "mode": "server",
                        "webhook_url": webhook_url,
                    },
                )
                return

            if path == "/api/session":
                qs = parse_qs(parsed.query)
                code = (qs.get("code") or [""])[0]
                try:
                    data = service.get_session_by_code(code)
                    self._send_json(HTTPStatus.OK, data)
                except PermissionError as exc:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except (ValueError, FileNotFoundError) as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return

            self._serve_static(path)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/save":
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 262_144:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Dữ liệu gửi lên không hợp lệ."})
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ValueError("Dữ liệu gửi lên không đúng định dạng.")
                    code = str(body.get("code") or "")
                    res = service.save_grade_by_code(code, body)
                    self._send_json(HTTPStatus.OK, res)
                except PermissionError as exc:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except (FileNotFoundError, KeyError) as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Đường dẫn không tồn tại."})

    return EvalHTTPHandler


def build_server(
    sheets_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8510,
    webhook_url: str = "",
) -> ReusableThreadingHTTPServer:
    service = BlindSheetService(sheets_dir=sheets_dir)
    return ReusableThreadingHTTPServer((host, port), create_handler(service, webhook_url=webhook_url))


def main() -> None:
    parser = argparse.ArgumentParser(description="Giao diện web đánh giá câu trả lời pháp lý tự động.")
    parser.add_argument("--sheets-dir", default=str(DEFAULT_SHEETS_DIR), help="Thư mục chứa các phiếu chấm điểm")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ lắng nghe")
    parser.add_argument("--port", type=int, default=8510, help="Cổng chạy web")
    parser.add_argument("--webhook-url", default="", help="Đường dẫn Google Apps Script để đồng bộ Google Sheet")
    args = parser.parse_args()

    sheets_path = Path(args.sheets_dir).resolve()
    service = BlindSheetService(sheets_dir=sheets_path)
    codes = service.ensure_access_codes()

    server = ReusableThreadingHTTPServer((args.host, args.port), create_handler(service, webhook_url=args.webhook_url))
    base_url = f"http://{args.host}:{args.port}"
    print(f"Trang đánh giá đang chạy tại: {base_url}")
    print("Danh sách 5 mã truy cập riêng (gửi mỗi người đúng 1 mã hoặc đường dẫn riêng):")
    for code, meta in sorted(codes.items(), key=lambda kv: kv[1].get("sheet", "")):
        print(f"  - {meta.get('reviewer_label')}: {code}  |  {base_url}/?ma={code}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng máy chủ.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
