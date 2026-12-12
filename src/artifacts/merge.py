"""
Hợp nhất bản ghi cứu hộ (overlay) vào tệp shard JSONL/Gzip gốc theo luồng streaming.

Vai trò trong kiến trúc:
- Giữ bộ nhớ gọn khi ghép tập overlay vào các shard hàng nghìn văn bản, thay thế
  bản ghi lỗi theo `item_id` với độ phức tạp O(N + M) thay vì O(N²).
- Dùng chung cho cả `ocr_runner` lẫn lệnh CLI `cli.merge_artifacts`.
"""

from __future__ import annotations

import os
import sys
import json
import logging
from configs.logging_config import get_subsystem_logger
import argparse
from pathlib import Path
from typing import Dict, List, Any, Iterable

# Hỗ trợ chạy cả chế độ package lẫn standalone script
try:
    from .canonical import read_jsonl, write_jsonl, extract_item_id
except ImportError:
    from canonical import read_jsonl, write_jsonl, extract_item_id

logger = get_subsystem_logger("artifacts", "merge")


def merge_records(base: Iterable[dict], overlays: Iterable[Iterable[dict]]) -> List[dict]:
    """Hợp nhất danh sách bản ghi in-memory (dành cho tập dữ liệu nhỏ)."""
    records: Dict[str, dict] = {}
    order: List[str] = []

    def put(record: dict) -> None:
        raw_id = record.get("item_id") or record.get("doc_id") or record.get("id")
        item_id = str(raw_id or "").strip()
        if not item_id:
            raise ValueError("Bản ghi khuyết item_id/doc_id hợp lệ")
        if item_id not in records:
            order.append(item_id)
        records[item_id] = record

    for record in base:
        put(record)
    for overlay in overlays:
        for record in overlay:
            put(record)
    return [records[item_id] for item_id in order]


def merge_records_streaming(
    base_path: Path | str,
    overlay_paths: List[Path | str],
    output_path: Path | str
) -> Dict[str, int]:
    """Hợp nhất stream tiết kiệm RAM: ghi đè bản ghi cũ và bổ sung bản ghi mới với độ phức tạp O(N)."""
    b_path = Path(base_path)
    out_path = Path(output_path)

    overlay_map: Dict[str, Dict[str, Any]] = {}
    overlay_new_order: List[str] = []
    seen_overlay_ids = set()

    for o_path in overlay_paths:
        p = Path(o_path)
        if not p.exists():
            logger.warning("Bỏ qua overlay không tồn tại: %s", p)
            continue
        for record in read_jsonl(p, require_item_id=True):
            item_id = extract_item_id(record)
            if item_id not in seen_overlay_ids:
                seen_overlay_ids.add(item_id)
                overlay_new_order.append(item_id)
            overlay_map[item_id] = record

    overwritten_count = 0
    base_count = 0
    consumed_overlay_ids = set()

    def record_generator():
        nonlocal overwritten_count, base_count
        if b_path.exists():
            for base_record in read_jsonl(b_path, require_item_id=True):
                base_count += 1
                item_id = extract_item_id(base_record)
                if item_id in overlay_map:
                    yield overlay_map[item_id]
                    consumed_overlay_ids.add(item_id)
                    overwritten_count += 1
                else:
                    yield base_record

        for item_id in overlay_new_order:
            if item_id not in consumed_overlay_ids:
                yield overlay_map[item_id]

    total_written = write_jsonl(out_path, record_generator())
    stats = {
        "base_records": base_count,
        "overwritten_records": overwritten_count,
        "appended_records": total_written - base_count,
        "total_final_records": total_written,
    }
    logger.info("Hoàn tất hợp nhất: %s", stats)
    return stats


def main() -> int:
    """Điểm vào CLI phục vụ cli/merge_artifacts.py."""
    parser = argparse.ArgumentParser(description="Hợp nhất các tệp overlay/retry vào Artifacts chuẩn")
    parser.add_argument("--base", required=True, help="Đường dẫn file JSONL/GZ gốc")
    parser.add_argument("--overlays", nargs="+", required=True, help="Danh sách các file overlay cần đè")
    parser.add_argument("--output", required=True, help="Đường dẫn file kết quả đầu ra")
    args = parser.parse_args()

    try:
        merge_records_streaming(args.base, args.overlays, args.output)
        return 0
    except Exception as exc:
        logger.error("Lỗi hợp nhất artifacts: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())