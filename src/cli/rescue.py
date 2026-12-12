"""
Giao diện dòng lệnh chuẩn (CLI) điều phối quy trình cứu hộ ngữ liệu & dựng shard overlay.

Thay thế toàn bộ các script cứu hộ rời rạc trước đây bằng một điểm vào thống nhất
(`python -m cli.rescue --mode vbpl|chinhphu|salvage-html|overlay|all`), dùng chung logic
tại `src/pipeline/corpus_rescue.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from configs.paths import RAW_PDFS_DIR, RAW_SHARDS_DIR, REPORTS_DIR  # noqa: E402
from pipeline.corpus_rescue import (  # noqa: E402
    merge_rescues_into_overlay,
    run_chinhphu_empty_rescue,
    run_chinhphu_html_salvage,
    run_vbpl_pdf_rescue,
)


def main() -> int:
    """Thực thi từng bước hoặc toàn trình cứu hộ ngữ liệu pháp luật."""
    ap = argparse.ArgumentParser(description="CLI cứu hộ ngữ liệu (PDF VBPL, Cổng Chính phủ, HTML/DOCX, Shard Overlay).")
    ap.add_argument(
        "--mode",
        choices=["vbpl", "chinhphu", "salvage-html", "overlay", "all"],
        default="overlay",
        help="Chế độ chạy: vbpl | chinhphu | salvage-html | overlay | all",
    )
    ap.add_argument("--scope", choices=["core", "central", "all"], default="central", help="Phạm vi tải bù Cổng Chính phủ")
    ap.add_argument("--limit", type=int, default=0, help="Giới hạn số văn bản (0 = toàn bộ)")
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 2)), help="Số tiến trình OCR song song")
    ap.add_argument("--concurrency", type=int, default=6, help="Số kết nối tải PDF song song từ VBPL")
    ap.add_argument("--pdf-dir", default=str(RAW_PDFS_DIR))
    ap.add_argument("--shards-dir", default=str(RAW_SHARDS_DIR))
    ap.add_argument("--reports-dir", default=str(REPORTS_DIR))
    ap.add_argument("--include-needs-review", action="store_true")
    args = ap.parse_args()

    pdf_dir = Path(args.pdf_dir)
    shards_dir = Path(args.shards_dir)
    reports_dir = Path(args.reports_dir)
    summary = {}

    if args.mode in ("vbpl", "all"):
        summary["vbpl"] = run_vbpl_pdf_rescue(
            pdf_dir=pdf_dir,
            out_dir=reports_dir,
            limit=args.limit,
            concurrency=args.concurrency,
            workers=args.workers,
            keep_text=True,
        )
    if args.mode in ("chinhphu", "all"):
        summary["chinhphu"] = run_chinhphu_empty_rescue(
            scope=args.scope,
            pdf_dir=pdf_dir,
            out_dir=reports_dir,
            limit=args.limit,
            workers=min(4, args.workers),
            keep_text=True,
        )
    if args.mode in ("salvage-html", "all"):
        summary["salvage_html"] = run_chinhphu_html_salvage(results_path=reports_dir / "chinhphu_rescue_results.jsonl")
    if args.mode in ("overlay", "all"):
        summary["overlay"] = merge_rescues_into_overlay(
            shards_dir=shards_dir,
            reports_dir=reports_dir,
            include_needs_review=args.include_needs_review,
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
