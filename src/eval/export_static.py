#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Đóng gói giao diện đánh giá thành thư mục web tĩnh sẵn sàng đưa lên mạng (GitHub Pages / Vercel / Netlify).

Cách chạy:
    PYTHONPATH=src python3 -m eval.export_static \
        --sheets-dir outputs/calibration/sheets \
        --out-dir outputs/calibration/web_dist \
        --webhook-url "https://script.google.com/macros/s/.../exec" \
        --public-url "https://ten-trang-web-cua-ban.vercel.app"
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval.server.sheet_service import BlindSheetService, hash_access_code

WEB_DIR = Path(__file__).resolve().parent / "web"
DEFAULT_SHEETS_DIR = ROOT_DIR / "outputs" / "calibration" / "sheets"
DEFAULT_DIST_DIR = ROOT_DIR / "outputs" / "calibration" / "web_dist"


def export_static_bundle(
    sheets_dir: Path,
    out_dir: Path,
    webhook_url: str = "",
    public_url: str = "",
) -> Path:
    service = BlindSheetService(sheets_dir=sheets_dir)
    codes = service.ensure_access_codes()
    if not codes:
        raise FileNotFoundError(f"Không tìm thấy phiếu annotator_*.csv trong {sheets_dir}")

    out_dir = Path(out_dir).resolve()
    data_dir = out_dir / "data"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    for static_name in ("index.html", "styles.css", "app.js"):
        shutil.copy2(WEB_DIR / static_name, out_dir / static_name)

    (out_dir / "config.json").write_text(
        json.dumps({"mode": "static", "webhook_url": webhook_url.strip()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    guide_lines = [
        "DANH SÁCH 5 MÃ TRUY CẬP RIÊNG (CHỈ LƯU NỘI BỘ, KHÔNG ĐƯA TỆP NÀY LÊN WEB)",
        "=" * 72,
    ]
    base = public_url.rstrip("/")

    for code, meta in sorted(codes.items(), key=lambda kv: kv[1].get("sheet", "")):
        session = service.get_session_by_code(code)
        # Đặt tên tệp theo mã băm SHA-256 của mã truy cập để người khác không dò ra bộ câu hỏi của nhau
        hashed = hash_access_code(code)
        public_payload = {
            "reviewer_label": session["reviewer_label"],
            "total": session["total"],
            "items": session["items"],
        }
        (data_dir / f"{hashed}.json").write_text(
            json.dumps(public_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        link = f"{base}/?ma={code}" if base else f"?ma={code}"
        guide_lines.append(f"- {session['reviewer_label']} ({meta.get('sheet')}): Mã = {code}  |  Đường dẫn: {link}")

    codes_summary = Path(sheets_dir).resolve() / "DANH_SACH_MA_TRUY_CAP.txt"
    codes_summary.write_text("\n".join(guide_lines) + "\n", encoding="utf-8")
    print(f"[OK] Đã xuất gói web tĩnh tại: {out_dir}")
    print(f"[OK] Đã lưu danh sách 5 mã bí mật nội bộ tại: {codes_summary}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Đóng gói giao diện chấm điểm thành bộ web tĩnh.")
    ap.add_argument("--sheets-dir", default=str(DEFAULT_SHEETS_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_DIST_DIR))
    ap.add_argument("--webhook-url", default="", help="Đường dẫn Google Apps Script để tự ghi vào Google Sheet")
    ap.add_argument("--public-url", default="", help="Tên miền web sau khi đẩy lên mạng (tùy chọn để in sẵn link)")
    args = ap.parse_args()
    export_static_bundle(
        sheets_dir=Path(args.sheets_dir),
        out_dir=Path(args.out_dir),
        webhook_url=args.webhook_url,
        public_url=args.public_url,
    )


if __name__ == "__main__":
    main()
