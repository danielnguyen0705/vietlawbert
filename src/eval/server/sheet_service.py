"""Dịch vụ đọc/ghi nguyên tử các phiếu chấm mù CSV cho giao diện thẩm định RQ4.

Bảo đảm tuyệt đối 2 nguyên tắc:
1. Chấm mù đơn (Single-Blind): chỉ đọc và trả về danh sách trường được phép (`BLIND_COLUMNS`),
   không bao giờ nạp hay trả về bất kỳ cột điểm số, lý do hay mã lỗi nào của LLM-Judge.
2. Toàn vẹn tệp (Atomic Write + Path Guard): chỉ chấp nhận tên tệp dạng `annotator_XX.csv`
   trong thư mục `sheets_dir` và ghi nguyên tử qua tệp tạm để không làm hỏng CSV khi nhiều
   người cùng chấm trên mạng nội bộ.
"""

from __future__ import annotations

import csv
import os
import re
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
    """Chuẩn hóa điểm đầu vào về '', '0.0', '0.5' hoặc '1.0'."""
    if value is None:
        return ""
    raw = str(value).strip().replace(",", ".")
    if raw == "":
        return ""
    if raw not in ALLOWED_SCORES:
        raise ValueError(f"Điểm không hợp lệ '{raw}'. Chỉ chấp nhận 0.0, 0.5 hoặc 1.0.")
    return f"{float(raw):.1f}"


def _normalize_tags(raw: Any) -> str:
    """Chuẩn hóa danh sách mã lỗi người chấm thành chuỗi phân tách bằng dấu chấm phẩy."""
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


def parse_context_blocks(raw_contexts: str) -> List[Dict[str, str]]:
    """Tách chuỗi `Retrieved_Contexts` thành các thẻ điều luật có cấu trúc để hiển thị rõ."""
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
                elif "[Cảnh báo hiệu lực Neo4j]:" in seg:
                    warning = seg.split("]:", 1)[1].strip()
                elif "[Cầu nối đồ thị]:" in seg:
                    bridge = seg.split("]:", 1)[1].strip()
        else:
            body = chunk

        blocks.append(
            {
                "index": str(idx),
                "doc_number": doc_num,
                "hierarchy_path": hierarchy,
                "bridge": bridge,
                "temporal_warning": warning,
                "content": body,
            }
        )
    return blocks


def _is_row_completed(row: Dict[str, str]) -> bool:
    return all(
        str(row.get(col) or "").strip() != ""
        for col in ("Human_Faithfulness", "Human_Relevance", "Human_Precision")
    )


class BlindSheetService:
    """Quản lý truy xuất và lưu trữ phiếu chấm mù CSV với khóa đồng bộ theo luồng."""

    def __init__(self, sheets_dir: Path):
        self.sheets_dir = Path(sheets_dir).resolve()
        self._lock = threading.Lock()

    def _safe_sheet_path(self, filename: str) -> Path:
        name = Path(filename).name
        if name != filename or not ALLOWED_SHEET_RE.match(name):
            raise ValueError(f"Tên phiếu không hợp lệ: {filename}")
        target = (self.sheets_dir / name).resolve()
        if target.parent != self.sheets_dir or not target.exists():
            raise FileNotFoundError(f"Không tìm thấy phiếu chấm: {name}")
        return target

    @staticmethod
    def _read_rows(path: Path) -> List[Dict[str, str]]:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            raw_rows = list(csv.DictReader(f))
        sanitized: List[Dict[str, str]] = []
        for r in raw_rows:
            sanitized.append({col: str(r.get(col, "") or "") for col in BLIND_COLUMNS})
        return sanitized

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

    def list_sheets(self) -> List[Dict[str, Any]]:
        """Liệt kê tất cả phiếu `annotator_*.csv` kèm tiến độ hoàn thành."""
        if not self.sheets_dir.exists():
            return []
        result: List[Dict[str, Any]] = []
        with self._lock:
            for p in sorted(self.sheets_dir.glob("annotator_*.csv")):
                if not ALLOWED_SHEET_RE.match(p.name):
                    continue
                rows = self._read_rows(p)
                done = sum(1 for r in rows if _is_row_completed(r))
                result.append(
                    {
                        "name": p.name,
                        "label": p.stem.replace("annotator_", "Người chấm "),
                        "total": len(rows),
                        "completed": done,
                    }
                )
        return result

    def get_sheet(self, filename: str) -> Dict[str, Any]:
        """Trả toàn bộ dữ liệu chấm mù của 1 phiếu (đã tách ngữ cảnh thành thẻ)."""
        with self._lock:
            path = self._safe_sheet_path(filename)
            rows = self._read_rows(path)

        items: List[Dict[str, Any]] = []
        for idx, r in enumerate(rows, 1):
            tags_str = r.get("Human_Error_Tags", "")
            tags_list = [t for t in re.split(r"[,;\s]+", tags_str) if t]
            items.append(
                {
                    "order": idx,
                    "sample_id": r["Sample_ID"],
                    "qid": r["QID"],
                    "dataset": r["Dataset"],
                    "drift_status": r["Drift_Status"],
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
            "name": path.name,
            "label": path.stem.replace("annotator_", "Người chấm "),
            "total": len(items),
            "completed": done,
            "items": items,
        }

    def save_item_grade(self, filename: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Cập nhật điểm của 1 câu theo `sample_id` và ghi nguyên tử xuống CSV."""
        sample_id = str(payload.get("sample_id") or "").strip()
        if not sample_id:
            raise ValueError("Thiếu trường sample_id.")

        faith = _normalize_score(payload.get("human_faithfulness"))
        rel = _normalize_score(payload.get("human_relevance"))
        prec = _normalize_score(payload.get("human_precision"))
        tags = _normalize_tags(payload.get("human_error_tags"))
        note = str(payload.get("human_note") or "").strip()

        with self._lock:
            path = self._safe_sheet_path(filename)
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
                raise KeyError(f"Không tìm thấy Sample_ID='{sample_id}' trong {filename}.")

            self._write_rows_atomic(path, rows)
            completed = sum(1 for r in rows if _is_row_completed(r))

        return {
            "saved": True,
            "sample_id": sample_id,
            "completed": completed,
            "total": len(rows),
            "item_completed": bool(faith and rel and prec),
        }

    def read_csv_bytes(self, filename: str) -> bytes:
        with self._lock:
            path = self._safe_sheet_path(filename)
            return path.read_bytes()

    def read_rubric(self) -> str:
        rubric_path = self.sheets_dir / "RUBRIC_HUONG_DAN_CHAM.md"
        if rubric_path.exists():
            return rubric_path.read_text(encoding="utf-8")
        return "Chưa tìm thấy tệp RUBRIC_HUONG_DAN_CHAM.md trong thư mục phiếu chấm."
