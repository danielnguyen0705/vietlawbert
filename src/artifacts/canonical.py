"""
Tiện ích chuẩn hóa tệp artifact JSONL/Gzip và ghi nguyên tử cho pipeline VietLawBERT.

Vai trò trong kiến trúc:
- Đọc/ghi streaming `.jsonl` và `.jsonl.gz` bằng tệp tạm nguyên tử (`.tmp`) để tránh
  hỏng tệp nếu tiến trình dừng đột ngột.
- Tự động chọn đúng bản shard chính thức (ưu tiên `.rescued.jsonl.gz` thay bản gốc,
  loại tệp cách ly `.quarantine`) và sinh bảng kê đối soát `artifact_manifest`.
"""

from __future__ import annotations

import os
import gzip
import json
import hashlib
from pathlib import Path
from typing import Iterator, Dict, Any, List, Optional, Iterable


def read_jsonl(path: Path | str, require_item_id: bool = True) -> Iterator[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp: {p}")

    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            clean_line = line.strip()
            if not clean_line:
                continue
            try:
                record = json.loads(clean_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Lỗi JSON tại {p.name} dòng {line_no}: {exc}") from exc

            if require_item_id:
                raw_id = record.get("item_id") or record.get("doc_id") or record.get("id")
                if not str(raw_id or "").strip():
                    raise ValueError(f"{p}: dòng {line_no} không có item_id")

            yield record


def write_jsonl(path: Path | str, records: Iterable[Dict[str, Any]]) -> int:
    dest_path = Path(path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_name(f"{dest_path.name}.tmp_{os.getpid()}")

    opener = gzip.open if dest_path.suffix == ".gz" else open
    count = 0
    try:
        with opener(temp_path, "wt", encoding="utf-8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        temp_path.replace(dest_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    return count


def canonical_artifacts(input_dir: Path | str, expected_shards: Optional[int] = None) -> List[Path]:
    """
    Quét và sắp xếp danh mục Shards chuẩn hóa.
    Tự động thay thế Shard gốc bằng bản .rescued. nếu có và loại trừ tệp rác/tạm.
    """
    dir_path = Path(input_dir)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Đường dẫn không phải thư mục: {dir_path}")

    # Nhận diện linh hoạt mọi tệp Shard .jsonl.gz hợp lệ (crawl_pages_*, shard_*, v.v.)
    all_shards = sorted(
        path for path in dir_path.glob("*.jsonl.gz")
        if ".rescued." not in path.name
        and not path.name.endswith(".quarantine.jsonl.gz")
        and not path.name.endswith(".corrupted.jsonl.gz")
        and not path.name.endswith(".tmp")
    )

    selected: List[Path] = []
    for base in all_shards:
        rescued = base.with_name(base.name.replace(".jsonl.gz", ".rescued.jsonl.gz"))
        selected.append(rescued if rescued.exists() else base)

    if expected_shards is not None and len(selected) != expected_shards:
        raise ValueError(f"Kỳ vọng {expected_shards} shards, tìm thấy {len(selected)}")
    return selected


def encode_payload(record: Dict[str, Any]) -> bytes:
    """Tuần tự hóa JSON có sắp xếp khóa để bảo đảm mã băm SHA-256 tất định 100%."""
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def payload_hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def extract_item_id(record: Dict[str, Any]) -> str:
    raw_id = record.get("item_id") or record.get("doc_id") or record.get("id")
    item_id = str(raw_id or "").strip()
    if not item_id:
        raise KeyError(f"Bản ghi thiếu item_id/doc_id: {record}")
    return item_id


def artifact_manifest(paths: List[Path]) -> Dict[str, str]:
    manifest: Dict[str, str] = {}
    for path in paths:
        for record in read_jsonl(path, require_item_id=True):
            item_id = extract_item_id(record)
            if item_id in manifest:
                raise ValueError(f"Trùng lặp item_id '{item_id}' tại {path.name}")
            manifest[item_id] = payload_hash(encode_payload(record))
    return manifest