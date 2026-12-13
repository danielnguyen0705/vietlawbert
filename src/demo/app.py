# -*- coding: utf-8 -*-
"""
Điểm khởi động máy chủ Web Demo VietLawBERT (Kiến trúc tách bạch HTML/CSS/JS + Python REST API).

Vai trò trong hệ thống:
- Phục vụ bộ giao diện tĩnh trong `src/demo/web/` (`index.html`, `css/main.css`, `js/*.js`)
  bằng `ThreadingHTTPServer` đa luồng (không treo kết nối keep-alive, tương thích Linux/macOS/Windows,
  chạy hoàn toàn cục bộ không phụ thuộc CDN bên ngoài).
- Cung cấp các điểm cuối REST API nối trực tiếp tới tầng dịch vụ Python trong `src/demo/server/`:
  - `GET  /api/health`   : trạng thái máy chủ, chế độ backend (`MOCK` hoặc `REAL RAG`) và quy mô đồ thị.
  - `GET  /api/graph`    : dữ liệu đồ thị HIN đã phân cụm cộng đồng (650 văn bản, 1.805 cạnh, 12 cụm).
  - `POST /api/chat`     : truy xuất 4 tầng (`retrieval_service`) + sinh câu trả lời (`generation_service`)
                           + ghi nhật ký thực nghiệm (`interaction_service`).
  - `POST /api/feedback` : lưu đánh giá chất lượng câu trả lời (`feedback_service`).

Cách chạy:
    python3 src/demo/app.py --port 8505
    # Mở trình duyệt tại http://127.0.0.1:8505
"""

from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse


_HERE = Path(__file__).resolve()
_SRC = _HERE.parent.parent
_REPO = _SRC.parent
for _p in (str(_REPO), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from demo.config import DEFAULT_MODE, DEFAULT_TOP_K, FEEDBACK_FILE, RETRIEVAL_MODES, USE_MOCK_BACKEND
from demo.server.graph_service import load_graph_snapshot


WEB_DIR = _HERE.parent / "web"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | [%(levelname)s] | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("vietlawbert.demo.web")


def _safe_static_path(url_path: str) -> Path | None:
    rel = url_path.lstrip("/") or "index.html"
    candidate = (WEB_DIR / rel).resolve()
    web_root = WEB_DIR.resolve()
    if web_root not in candidate.parents and candidate != web_root:
        return None
    if candidate.is_dir():
        candidate = candidate / "index.html"
    return candidate if candidate.exists() and candidate.is_file() else None


def build_handler(use_mock: bool):
    """Tạo lớp HTTP handler dùng chung cấu hình backend cho máy chủ đa luồng."""

    class VietLawWebHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_bytes(self, status: int, content_type: str, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                graph = load_graph_snapshot()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "backend_mode": "MOCK" if use_mock else "REAL_RAG",
                        "retrieval_modes": RETRIEVAL_MODES,
                        "default_mode": DEFAULT_MODE,
                        "default_top_k": DEFAULT_TOP_K,
                        "graph_meta": graph.get("meta", {}),
                    },
                )
                return

            if path == "/api/graph":
                self._send_json(HTTPStatus.OK, load_graph_snapshot())
                return

            if path == "/favicon.ico":
                self._send_bytes(HTTPStatus.NO_CONTENT, "image/x-icon", b"")
                return

            file_path = _safe_static_path(path)
            if file_path is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Không tìm thấy tài nguyên yêu cầu."})
                return

            ctype, _ = mimetypes.guess_type(str(file_path))
            if not ctype:
                ctype = "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype = f"{ctype}; charset=utf-8"
            self._send_bytes(HTTPStatus.OK, ctype, file_path.read_bytes())

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"JSON không hợp lệ: {exc}"})
                return

            if path == "/api/chat":
                query = str(body.get("query") or "").strip()
                if not query:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Câu hỏi không được để trống."})
                    return
                mode = str(body.get("mode") or DEFAULT_MODE)
                top_k = max(1, min(20, int(body.get("top_k") or DEFAULT_TOP_K)))

                try:
                    from demo.server.generation_service import generate
                    from demo.server.interaction_service import log_interaction
                    from demo.server.retrieval_service import retrieve
                except ModuleNotFoundError as exc:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": f"Thiếu gói phụ thuộc Python ({exc}). Hãy kích hoạt venv trước khi hỏi đáp RAG."},
                    )
                    return

                ret_res = retrieve(query=query, top_k=top_k, mode=mode, use_mock=use_mock)
                docs = ret_res.get("docs", [])
                gen_res = generate(query=query, docs=docs, mode=mode, use_mock=use_mock)

                try:
                    log_interaction(
                        query=query,
                        mode=mode,
                        top_k=top_k,
                        docs=docs,
                        answer=gen_res.get("answer", ""),
                        metrics={
                            "retrieval_ms": ret_res.get("latency_ms", 0.0),
                            "generation_ms": gen_res.get("latency_ms", 0.0),
                            "attribution_score": gen_res.get("attribution_score", 0.0),
                            "model_used": gen_res.get("model_used", ""),
                        },
                    )
                except Exception as log_exc:
                    logger.warning("Không ghi được nhật ký hội thoại: %s", log_exc)

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "query": query,
                        "mode": mode,
                        "answer": gen_res.get("answer", ""),
                        "attribution_score": gen_res.get("attribution_score", 0.0),
                        "model_used": gen_res.get("model_used", ""),
                        "retrieval_ms": ret_res.get("latency_ms", 0.0),
                        "generation_ms": gen_res.get("latency_ms", 0.0),
                        "mock": bool(ret_res.get("mock") or gen_res.get("mock")),
                        "docs": docs,
                    },
                )
                return

            if path == "/api/feedback":
                try:
                    from demo.server.feedback_service import save_feedback

                    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
                    save_feedback(
                        query=str(body.get("query") or ""),
                        answer=str(body.get("answer") or ""),
                        rating=str(body.get("rating") or ""),
                        comment=str(body.get("comment") or ""),
                        mode=str(body.get("mode") or DEFAULT_MODE),
                    )
                    self._send_json(HTTPStatus.OK, {"status": "saved"})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Điểm cuối API không tồn tại."})

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.info("%s - %s", self.address_string(), fmt % args)

    return VietLawWebHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Khởi chạy ứng dụng Web Demo VietLawBERT (HTML/CSS/JS + Python API).")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ máy chủ (mặc định 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8505, help="Cổng HTTP (mặc định 8505)")
    parser.add_argument(
        "--real-backend",
        action="store_true",
        help="Kết nối trực tiếp tới 4 CSDL & LLM thật (mặc định đọc biến USE_MOCK_BACKEND trong .env)",
    )
    args = parser.parse_args()

    use_mock = False if args.real_backend else USE_MOCK_BACKEND
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    load_graph_snapshot()

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((args.host, args.port), build_handler(use_mock=use_mock))
    logger.info("VietLawBERT Web Demo sẵn sàng tại: http://%s:%d (chế độ: %s)", args.host, args.port, "MOCK" if use_mock else "REAL RAG")
    logger.info("Frontend tĩnh: %s", WEB_DIR)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Đã dừng máy chủ Web Demo.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
