"""
Bộ làm sạch văn bản hành chính và trích xuất siêu dữ liệu cơ bản cho văn bản pháp luật VN.

Vai trò trong kiến trúc:
- Chuẩn hóa mã Unicode (NFC), loại bỏ phần quốc hiệu/tiêu ngữ/nơi nhận/khối chữ ký thừa
  nhưng vẫn giữ nguyên phần căn cứ (khi bật `keep_preamble`) và toàn bộ điều khoản thi hành.
- Cung cấp các hàm trích xuất dự phòng cho loại văn bản, số hiệu và ngày có hiệu lực
  khi bản ghi thiếu siêu dữ liệu cấu trúc từ API.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

from configs.logging_config import get_subsystem_logger

logger = get_subsystem_logger("preprocess", "text_cleaner")

HEADER_PATTERNS = [
    re.compile(r"^\s*CỘNG\s*HÒA\s*XÃ\s*HỘI\s*CHỦ\s*NGHĨA\s*VIỆT\s*NAM\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*CHÍNH\s*PHỦ\s*[-–—|]*\s*CỘNG\s*HÒA\s*XÃ\s*HỘI\s*CHỦ\s*NGHĨA\s*VIỆT\s*NAM\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*Độc\s*lập\s*[-–—]\s*Tự\s*do\s*[-–—]\s*Hạnh\s*phúc\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*\*{0,2}\s*(?:CHÍNH\s*PHỦ|QUỐC\s*HỘI|ỦY\s*BAN\s*THƯỜNG\s*VỤ\s*QUỐC\s*HỘI)\s*\*{0,2}\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*\*{0,2}\s*(?:NGHỊ\s*ĐỊNH|QUYẾT\s*ĐỊNH|THÔNG\s*TƯ|NGHỊ\s*QUYẾT)\s*\*{0,2}\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*Số:\s*[\d]+(?:\s*[-–/]\s*[\w\-]+)+", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*[\w\s\.\,\-]+,\s*ngày\s+\d+\s+tháng\s+\d+\s+năm\s+\d+", re.IGNORECASE | re.MULTILINE),
]

SIGNATURE_PATTERNS = [
    re.compile(r"^\s*TM\.\s*(?:CHÍNH\s*PHỦ|THỦ\s*TƯỚNG|BỘ\s*TRƯỞNG|ỦY\s*BAN|HỘI\s*ĐỒNG)\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*KT\.\s*(?:THỦ\s*TƯỚNG|BỘ\s*TRƯỞNG|CHỦ\s*TỊCH)\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*_\s*\(Đã\s*ký\)\s*_\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*\(Đã\s*ký(?:\s*,\s*đóng\s*dấu)?\)\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*Ký\s*(?:như|ngày|tên)\s*[:\.]?", re.IGNORECASE | re.MULTILINE),
]

# Mở đầu KHỐI KÝ (biến thể dấu chấm TM./KT./TL. không dùng \b sau '.', biến thể gạch chéo T/M, K/T).
SIGNATURE_BLOCK_START = re.compile(r"^\s*(?:TM\.|KT\.|TL\.|T\s*/\s*M\b|K\s*/\s*T\b|THỪA\s*LỆNH\b)", re.IGNORECASE)
# Dòng chức danh người ký đứng RIÊNG (chữ ký cuối văn bản: 'THỦ TƯỚNG', 'PHÓ CHỦ TỊCH', 'BỘ TRƯỞNG'...).
SIGNATURE_TITLE_LINE = re.compile(
    r"^\s*(?:THỦ\s*TƯỚNG|PHÓ\s*THỦ\s*TƯỚNG|CHỦ\s*TỊCH|PHÓ\s*CHỦ\s*TỊCH|THỨ\s*TRƯỞNG|BỘ\s*TRƯỞNG"
    r"|TỔNG\s*GIÁM\s*ĐỐC|GIÁM\s*ĐỐC|TỔNG\s*CỤC\s*TRƯỞNG|CỤC\s*TRƯỞNG|VỤ\s*TRƯỞNG|CHÁNH\s*ÁN|VIỆN\s*TRƯỞNG)\s*$",
    re.IGNORECASE)

NOI_NHAN_START_PATTERN = re.compile(r"^\s*(?:[-*]\s*)?Nơi\s*nhận\s*[:\.]?", re.IGNORECASE)
STRUCTURAL_BOUNDARY_PATTERN = re.compile(
    r"^\s*(?:#{1,6}\s*|Điều\s+\d+[a-zA-ZđĐ]?|CHƯƠNG\s+[IVXLCDM\d]+|MỤC\s+\d+|PHẦN\s+[IVXLCDM\d]+)",
    re.IGNORECASE,
)
# Ranh giới phụ lục / văn bản ban hành kèm theo sau khối chữ ký (không được để in_signature nuốt mất).
ATTACHED_BOUNDARY_PATTERN = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:PHỤ\s*LỤC|QUY\s*CHẾ|QUY\s*ĐỊNH|ĐIỀU\s*LỆ|NỘI\s*QUY|MẪU\s*SỐ)\b",
    re.IGNORECASE,
)

PAGE_NUMBER_PATTERN = re.compile(r"^\s*(?:Trang|Page|P)\s*[:\.]?\s*\d+\s*(?:/\s*\d+)?\s*$", re.IGNORECASE)
NUMERIC_PAGE_PATTERN = re.compile(r"^\s*\d+\s*/\s*\d+\s*$")
EMPTY_TABLE_PATTERN = re.compile(r"^\|[\s\-|:]*\|$")
MARKDOWN_RULE_PATTERN = re.compile(r"^\s*\\?[-–—*]{3,}\s*$")

PREAMBLE_LINE_PATTERN = re.compile(
    r"^\s*_?(?:Căn\s*cứ|Theo\s+đề\s+nghị|Xét\s+đề\s+nghị|Để\s+tạo\s+nguồn)\b",
    re.IGNORECASE,
)


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).strip()


def clean_boilerplate(text: str, keep_preamble: bool = False) -> str:
    """Loại bỏ siêu dữ liệu thừa và boilerplate khỏi văn bản pháp luật."""
    if not text:
        return ""

    text = normalize_unicode(text)
    lines = text.split("\n")
    cleaned_lines = []
    in_noi_nhan = False
    in_signature = False
    body_started = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue

        if STRUCTURAL_BOUNDARY_PATTERN.match(stripped) or ATTACHED_BOUNDARY_PATTERN.match(stripped):
            body_started = True
            in_signature = False   # gặp Điều/Chương/Phụ lục/Quy chế mới → đóng khối chữ ký
            in_noi_nhan = False

        # Khối ký: một khi mở, bỏ mọi dòng (chức danh + tên người ký) đến ranh giới cấu trúc kế.
        if in_signature:
            continue
        if SIGNATURE_BLOCK_START.match(stripped) or SIGNATURE_TITLE_LINE.match(stripped):
            in_signature = True
            continue

        if NOI_NHAN_START_PATTERN.match(stripped):
            in_noi_nhan = True
            continue

        if in_noi_nhan:
            if STRUCTURAL_BOUNDARY_PATTERN.match(stripped) or MARKDOWN_RULE_PATTERN.match(stripped):
                in_noi_nhan = False
            elif stripped.startswith("-") or stripped.startswith("*") or len(stripped) < 80:
                continue
            else:
                in_noi_nhan = False

        if not body_started:
            if any(pat.search(stripped) for pat in HEADER_PATTERNS):
                continue
            if not keep_preamble and PREAMBLE_LINE_PATTERN.match(stripped):
                continue

        if any(pat.search(stripped) for pat in SIGNATURE_PATTERNS):
            continue

        if PAGE_NUMBER_PATTERN.match(stripped) or NUMERIC_PAGE_PATTERN.match(stripped):
            continue

        if EMPTY_TABLE_PATTERN.match(stripped) or MARKDOWN_RULE_PATTERN.match(stripped):
            continue

        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def extract_preamble(text: str) -> Optional[str]:
    if not text:
        return None

    text = normalize_unicode(text)
    preamble_lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if STRUCTURAL_BOUNDARY_PATTERN.match(stripped):
            break
        if PREAMBLE_LINE_PATTERN.match(stripped):
            preamble_lines.append(stripped)

    return "\n".join(preamble_lines) if preamble_lines else None


def extract_doc_type(text: str) -> str:
    """Trích loại văn bản từ phần đầu, ưu tiên dòng tiêu đề độc lập trước rồi mới quét thân đầu.

    Bỏ qua các dòng mở đầu bằng 'CĂN CỨ' để tránh dòng 'Căn cứ Luật...' trong Nghị định/Thông tư
    làm nhận nhầm loại văn bản thành 'Luật'.
    """
    text_upper = normalize_unicode(text).upper()
    head = text_upper[:1000]

    # Đặt các loại cụ thể trước 'LUẬT' và ưu tiên khớp đầu dòng tiêu đề.
    doc_types = [
        ("HIẾN PHÁP", "Hiến pháp"),
        ("BỘ LUẬT", "Bộ luật"),
        ("THÔNG TƯ LIÊN TỊCH", "Thông tư liên tịch"),
        ("NGHỊ QUYẾT LIÊN TỊCH", "Nghị quyết liên tịch"),
        ("NGHỊ ĐỊNH", "Nghị định"),
        ("QUYẾT ĐỊNH", "Quyết định"),
        ("THÔNG TƯ", "Thông tư"),
        ("NGHỊ QUYẾT", "Nghị quyết"),
        ("PHÁP LỆNH", "Pháp lệnh"),
        ("CHỈ THỊ", "Chỉ thị"),
        ("QUY CHẾ", "Quy chế"),
        ("ĐIỀU LỆ", "Điều lệ"),
        ("LUẬT", "Luật"),
        ("LỆNH", "Lệnh"),
    ]

    # Ưu tiên 1: khớp ở đầu dòng (loại trừ dòng 'Căn cứ ...')
    non_preamble_lines = [
        ln.strip() for ln in head.splitlines()
        if ln.strip() and not ln.strip().startswith("CĂN CỨ")
    ]
    for ln in non_preamble_lines[:15]:
        for keyword, label in doc_types:
            if re.match(rf"^(?:#|\*|\s)*{keyword}\b", ln):
                return label

    # Ưu tiên 2: dự phòng tìm trong phần đầu đã loại các dòng 'Căn cứ ...'
    filtered_head = "\n".join(non_preamble_lines)
    for keyword, label in doc_types:
        if re.search(rf"(?:^|\n|\b){keyword}\b", filtered_head):
            return label

    return "Văn bản khác"


def extract_doc_number(text: str) -> Optional[str]:
    if not text:
        return None

    text_clean = normalize_unicode(text)
    match = re.search(r"Số\s*:\s*([0-9]+(?:\s*[-–/]\s*[\w\-]+)+)", text_clean, re.IGNORECASE)
    if match:
        return match.group(1).replace(" ", "").rstrip(".").upper()

    match_alt = re.search(r"\b(?:số|số\s+hiệu)\s+([0-9]+(?:\s*[-–/]\s*[\w\-]+)+)", text_clean, re.IGNORECASE)
    if match_alt:
        return match_alt.group(1).replace(" ", "").rstrip(".").upper()

    return None


def extract_effective_date(text: str) -> Optional[str]:
    """Trích xuất chuẩn xác ngày hiệu lực của văn bản và chuẩn hóa về ISO YYYY-MM-DD."""
    if not text:
        return None

    text_clean = normalize_unicode(text)
    date_match = re.search(
        r"(?:có\s+hiệu\s+lực|hiệu\s+lực\s+thi\s+hành|thi\s+hành)(?:[^\d\n]{1,40})?"
        r"(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})",
        text_clean,
        re.IGNORECASE,
    )
    if date_match:
        day, month, year = date_match.group(1), date_match.group(2), date_match.group(3)
        return f"{year}-{int(month):02d}-{int(day):02d}"

    if re.search(r"kể\s+từ\s+ngày\s+(?:ký|ban\s+hành|thông\s+qua)", text_clean, re.IGNORECASE):
        return "Kể từ ngày ban hành"

    return None