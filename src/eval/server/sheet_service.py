"""Dịch vụ quản lý phiếu đánh giá và 5 mã truy cập riêng cho người chấm chuyên ngành Luật.

Bảo đảm hai nguyên tắc cốt lõi:
1. Chỉ nạp và trả đúng các trường được phép cho người chấm (ẩn hoàn toàn điểm số,
   lý do chấm của hệ thống tự động và mọi nhãn phân tầng nội bộ).
2. Phân quyền theo mã truy cập bí mật: mỗi người chấm có 1 mã riêng trong
   `access_codes.json`, chỉ mở và lưu đúng bộ 30 câu của riêng mình bằng ghi nguyên tử.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

ALLOWED_SHEET_RE = re.compile(r"^annotator_\d{2,3}\.csv$")
ALLOWED_SCORES = {"", "0", "0.0", "0.5", "1", "1.0"}
VALID_ERROR_TAGS = ["NONE", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10"]

BLIND_COLUMNS = [
    "Sample_ID",
    "QID",
    "Dataset",
    "Drift_Status",
    "Query",
    "Retrieved_Contexts",
    "Generated_Answer",
    "Human_Faithfulness",
    "Human_Relevance",
    "Human_Precision",
    "Human_Error_Tags",
    "Human_Note",
]


def _normalize_score(value: Any) -> str:
    """Chuẩn hóa điểm về '', '0.0', '0.5' hoặc '1.0'."""
    if value is None:
        return ""
    raw = str(value).strip().replace(",", ".")
    if raw == "":
        return ""
    if raw not in ALLOWED_SCORES:
        raise ValueError("Mức điểm không hợp lệ. Vui lòng chọn 0 điểm, 0,5 điểm hoặc 1 điểm.")
    return f"{float(raw):.1f}"


def _normalize_tags(raw: Any) -> str:
    """Chuẩn hóa danh sách phân loại sai sót thành mã lưu trữ chuẩn (`NONE` hoặc `E1`..`E10`)."""
    if raw is None:
        return ""
    if isinstance(raw, list):
        parts = [str(x).strip().upper() for x in raw if str(x).strip()]
    else:
        parts = [p.strip().upper() for p in re.split(r"[,;\s]+", str(raw)) if p.strip()]
    valid_set = set(VALID_ERROR_TAGS)
    cleaned = [p for p in parts if p in valid_set]
    if not cleaned:
        return ""
    if len(cleaned) > 1 and "NONE" in cleaned:
        cleaned = [p for p in cleaned if p != "NONE"]
    return ";".join(dict.fromkeys(cleaned))


def hash_access_code(code: str) -> str:
    """Băm SHA-256 mã truy cập để đặt tên tệp dữ liệu tĩnh an toàn."""
    return hashlib.sha256(code.strip().upper().encode("utf-8")).hexdigest()[:24]


def parse_context_blocks(raw_contexts: str) -> List[Dict[str, str]]:
    """Tách chuỗi ngữ cảnh thành từng đoạn văn bản pháp luật sạch sẽ, không còn thuật ngữ kỹ thuật."""
    text = str(raw_contexts or "").strip()
    if not text:
        return []

    raw_parts = re.split(r"\n---\n", text)
    blocks: List[Dict[str, str]] = []
    for idx, part in enumerate(raw_parts, 1):
        chunk = part.strip()
        if not chunk:
            continue
        lines = chunk.splitlines()
        first = lines[0].strip() if lines else ""
        body = "\n".join(lines[1:]).strip() if len(lines) > 1 else chunk

        doc_num = ""
        hierarchy = ""
        warning = ""
        bridge = ""

        if first.startswith("[Đoạn"):
            segments = [s.strip() for s in first.split("|")]
            m_doc = re.search(r"Văn bản:\s*(.+)$", segments[0])
            if m_doc:
                doc_num = m_doc.group(1).strip()
            for seg in segments[1:]:
                if seg.startswith("Vị trí:"):
                    hierarchy = seg.split(":", 1)[1].strip()
                elif "Cảnh báo hiệu lực" in seg and "]:" in seg:
                    warning = seg.split("]:", 1)[1].strip()
                elif "Cầu nối đồ thị" in seg and "]:" in seg:
                    bridge = seg.split("]:", 1)[1].strip()
        else:
            body = chunk

        # Gỡ các thẻ kỹ thuật [META]/[HIERARCHY]/[CONTENT] nếu có ở phần thân để người đọc dễ theo dõi
        body_clean = re.sub(r"^\s*\[META\]\s*", "Thông tin văn bản: ", body, flags=re.MULTILINE)
        body_clean = re.sub(r"^\s*\[HIERARCHY\]\s*", "Vị trí điều khoản: ", body_clean, flags=re.MULTILINE)
        body_clean = re.sub(r"^\s*\[CONTENT\]\s*", "", body_clean, flags=re.MULTILINE).strip()

        blocks.append(
            {
                "index": str(idx),
                "doc_number": doc_num,
                "hierarchy_path": hierarchy,
                "related_note": bridge,
                "effect_note": warning,
                "content": body_clean,
            }
        )
    return blocks


def _is_row_completed(row: Dict[str, str]) -> bool:
    return all(
        str(row.get(col) or "").strip() != ""
        for col in ("Human_Faithfulness", "Human_Relevance", "Human_Precision")
    )


class BlindSheetService:
    """Quản lý truy xuất theo mã bí mật và lưu nguyên tử các phiếu chấm điểm."""

    def __init__(self, sheets_dir: Path):
        self.sheets_dir = Path(sheets_dir).resolve()
        self.codes_file = self.sheets_dir / "access_codes.json"
        self._lock = threading.Lock()
        self.ensure_access_codes()

    def ensure_access_codes(self) -> Dict[str, Dict[str, str]]:
        """Bảo đảm mỗi tệp `annotator_XX.csv` có đúng 1 mã truy cập riêng cố định trong `access_codes.json`."""
        with self._lock:
            existing: Dict[str, Dict[str, str]] = {}
            if self.codes_file.exists():
                try:
                    raw = json.loads(self.codes_file.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        existing = raw
                except Exception:
                    existing = {}

            sheet_to_code = {meta.get("sheet"): code for code, meta in existing.items() if isinstance(meta, dict)}
            changed = False

            if self.sheets_dir.exists():
                for p in sorted(self.sheets_dir.glob("annotator_*.csv")):
                    if not ALLOWED_SHEET_RE.match(p.name):
                        continue
                    if p.name not in sheet_to_code:
                        num = p.stem.replace("annotator_", "")
                        token = secrets.token_hex(2).upper()
                        code = f"LUAT-{num}-{token}"
                        while code in existing:
                            code = f"LUAT-{num}-{secrets.token_hex(2).upper()}"
                        existing[code] = {
                            "sheet": p.name,
                            "reviewer_label": f"Người đánh giá số {int(num)}",
                        }
                        changed = True

            if changed or (existing and not self.codes_file.exists()):
                self.sheets_dir.mkdir(parents=True, exist_ok=True)
                self.codes_file.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
            return existing

    def _resolve_code(self, code: str) -> Dict[str, str]:
        cleaned = str(code or "").strip().upper()
        if not cleaned:
            raise PermissionError("Vui lòng nhập mã truy cập được cấp.")
        codes = self.ensure_access_codes()
        if cleaned not in codes:
            raise PermissionError("Mã truy cập không đúng. Vui lòng kiểm tra lại mã bạn được gửi.")
        meta = codes[cleaned]
        sheet_name = str(meta.get("sheet") or "")
        path = self._safe_sheet_path(sheet_name)
        return {
            "code": cleaned,
            "sheet": path.name,
            "path": str(path),
            "reviewer_label": str(meta.get("reviewer_label") or "Người đánh giá"),
        }

    def _safe_sheet_path(self, filename: str) -> Path:
        name = Path(filename).name
        if name != filename or not ALLOWED_SHEET_RE.match(name):
            raise ValueError(f"Tên phiếu không hợp lệ: {filename}")
        target = (self.sheets_dir / name).resolve()
        if target.parent != self.sheets_dir or not target.exists():
            raise FileNotFoundError(f"Không tìm thấy phiếu đánh giá: {name}")
        return target

    @staticmethod
    def _read_rows(path: Path) -> List[Dict[str, str]]:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            raw_rows = list(csv.DictReader(f))
        return [{col: str(r.get(col, "") or "") for col in BLIND_COLUMNS} for r in raw_rows]

    @staticmethod
    def _write_rows_atomic(path: Path, rows: List[Dict[str, str]]) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=".eval_", suffix=".csv", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=BLIND_COLUMNS)
                w.writeheader()
                for r in rows:
                    w.writerow({col: r.get(col, "") for col in BLIND_COLUMNS})
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def get_session_by_code(self, code: str) -> Dict[str, Any]:
        """Mở đúng bộ 30 câu của 1 mã truy cập, ẩn hoàn toàn thông tin kỹ thuật nội bộ."""
        info = self._resolve_code(code)
        with self._lock:
            rows = self._read_rows(Path(info["path"]))

        items: List[Dict[str, Any]] = []
        for idx, r in enumerate(rows, 1):
            tags_str = r.get("Human_Error_Tags", "")
            tags_list = [t for t in re.split(r"[,;\s]+", tags_str) if t]
            items.append(
                {
                    "order": idx,
                    "sample_id": r["Sample_ID"],
                    "query": r["Query"],
                    "contexts": parse_context_blocks(r["Retrieved_Contexts"]),
                    "generated_answer": r["Generated_Answer"],
                    "human_faithfulness": r["Human_Faithfulness"],
                    "human_relevance": r["Human_Relevance"],
                    "human_precision": r["Human_Precision"],
                    "human_error_tags": tags_list,
                    "human_note": r["Human_Note"],
                    "completed": _is_row_completed(r),
                }
            )

        done = sum(1 for it in items if it["completed"])
        return {
            "code": info["code"],
            "reviewer_label": info["reviewer_label"],
            "total": len(items),
            "completed": done,
            "items": items,
        }

    def save_grade_by_code(self, code: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Lưu điểm cho 1 câu thuộc đúng mã truy cập đã xác thực."""
        info = self._resolve_code(code)
        sample_id = str(payload.get("sample_id") or "").strip()
        if not sample_id:
            raise ValueError("Thiếu định danh câu hỏi.")

        faith = _normalize_score(payload.get("human_faithfulness"))
        rel = _normalize_score(payload.get("human_relevance"))
        prec = _normalize_score(payload.get("human_precision"))
        tags = _normalize_tags(payload.get("human_error_tags"))
        note = str(payload.get("human_note") or "").strip()

        path = Path(info["path"])
        with self._lock:
            rows = self._read_rows(path)
            matched = False
            for r in rows:
                if str(r.get("Sample_ID", "")).strip() == sample_id:
                    r["Human_Faithfulness"] = faith
                    r["Human_Relevance"] = rel
                    r["Human_Precision"] = prec
                    r["Human_Error_Tags"] = tags
                    r["Human_Note"] = note
                    matched = True
                    break
            if not matched:
                raise KeyError("Không tìm thấy câu hỏi tương ứng trong phiếu của bạn.")

            self._write_rows_atomic(path, rows)
            completed = sum(1 for r in rows if _is_row_completed(r))

        return {
            "saved": True,
            "sample_id": sample_id,
            "completed": completed,
            "total": len(rows),
            "item_completed": bool(faith and rel and prec),
        }
