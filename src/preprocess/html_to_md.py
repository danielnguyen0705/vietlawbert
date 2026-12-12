"""
Bộ chuyển đổi văn bản pháp luật từ HTML gốc sang Markdown giữ cấu trúc bảng biểu và tiêu đề.

Vai trò trong kiến trúc:
- Gỡ bỏ thẻ DOM giao diện thừa (`script`, `style`, thanh điều hướng), chuyển đổi bảng HTML
  sang cú pháp bảng Markdown và chuẩn hóa các dòng tiêu đề phân cấp phục vụ tiền xử lý.
- Hỗ trợ chạy độc lập qua CLI trên thư mục tệp HTML cục bộ với mã hóa UTF-8 đa nền tảng.
"""

from __future__ import annotations

import os
import sys
import glob
import logging
from configs.logging_config import get_subsystem_logger
import re
from pathlib import Path
from bs4 import BeautifulSoup
import html2text

from configs.paths import RAW_HTML_DIR, PROCESSED_DIR, get_log_path

logger = get_subsystem_logger("preprocess", "html_to_md")


def tables_to_markdown(soup):
    """Chuyển mỗi <table> thành bảng Markdown dạng pipe (giữ hàng/cột) rồi thay node bảng bằng
    text đã định dạng. Chạy TRƯỚC get_text()/html2text để bảng không bị dẹt thành các dòng token rời
    (lỗi ca 16/2026/QĐ-UBND: STT/Hạng mục/Cơ cấu% tách dòng, số lìa khỏi nhãn)."""
    from bs4 import NavigableString
    # Duyệt ngược (bảng lồng bên trong trước, bảng ngoài sau) để không gây ValueError khi replace_with
    # và không nhân bản hàng của bảng con vào bảng cha.
    for table in reversed(soup.find_all("table")):
        rows_md = []
        for tr in table.find_all("tr"):
            cells = tr.find_all(["td", "th"])
            if not cells:
                continue
            vals = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)).replace("|", r"\|") for c in cells]
            rows_md.append("| " + " | ".join(vals) + " |")
            if len(rows_md) == 1:   # tách header sau hàng đầu → bảng Markdown hợp lệ
                rows_md.append("| " + " | ".join(["---"] * len(vals)) + " |")
        table.replace_with(NavigableString("\n" + "\n".join(rows_md) + "\n" if rows_md else ""))
    return soup


class HTMLConverter:
    def __init__(self):
        self.h2t = html2text.HTML2Text()
        self.h2t.ignore_links = True
        self.h2t.ignore_images = True
        self.h2t.body_width = 0
        self.h2t.protect_links = False

    @staticmethod
    def clean_html(html_content: str) -> str:
        """Dọn dẹp các thành phần điều hướng giao diện Web, chỉ giữ lại khung văn bản chính."""
        if not html_content:
            return ""

        soup = BeautifulSoup(html_content, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "button", "iframe"]):
            tag.decompose()

        main_content = (
            soup.find("div", class_="fulltext")
            or soup.find("div", id="toanvancontent")
            or soup.find("div", class_="content")
            or soup.find("body")
        )
        if main_content:
            tables_to_markdown(main_content)   # bảo toàn bảng trước khi html2text dẹt
            return str(main_content)
        return html_content

    @staticmethod
    def normalize_legal_markdown(text: str) -> str:
        """Chuẩn hóa tiêu đề phân cấp tuân thủ thể thức văn bản pháp luật Việt Nam."""
        if not text:
            return ""

        patterns = [
            (r"^(?:#|\*)*\s*(Phần\s+[IVXLCDM\d]+)\s*[:\.\*]*\s*(.*)$", r"# \1\n\2"),
            (r"^(?:#|\*)*\s*(Chương\s+[IVXLCDM\d]+)\s*[:\.\*]*\s*(.*)$", r"## \1\n\2"),
            (r"^(?:#|\*)*\s*(Mục\s+\d+)\s*[:\.\*]*\s*(.*)$", r"### \1\n\2"),
            (r"^(?:#|\*)*\s*(Tiểu\s+mục\s+\d+)\s*[:\.\*]*\s*(.*)$", r"#### \1\n\2"),
            (r"^(?:#|\*)*\s*(Điều\s+\d+[a-zA-Z]*)\s*[:\.\*]*\s*(.*)$", r"##### \1\n\2"),
            (r"^(?:#|\*)*\s*(Phụ\s+lục\s*[IVXLCDM\d]*)\s*[:\.\*]*\s*(.*)$", r"# \1\n\2"),
        ]

        for pat, repl in patterns:
            text = re.sub(pat, repl, text, flags=re.MULTILINE | re.IGNORECASE)

        # Rút gọn các dòng trống liên tiếp
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def convert_file(self, html_path: Path, output_path: Path) -> bool:
        """Chuyển đổi một tệp HTML đơn lẻ sang Markdown chuẩn."""
        try:
            with open(html_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()

            cleaned = self.clean_html(content)
            raw_md = self.h2t.handle(cleaned)
            final_md = self.normalize_legal_markdown(raw_md)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8", newline="\n") as f_out:
                f_out.write(final_md)

            return True
        except Exception as exc:
            logger.error(f"Lỗi chuyển đổi tệp {html_path.name}: {exc}")
            return False

    def convert_all(self, input_dir: Path = RAW_HTML_DIR, output_dir: Path = PROCESSED_DIR) -> int:
        """Chuyển đổi hàng loạt toàn bộ thư mục HTML sang Markdown."""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        html_files = sorted(list(input_dir.glob("*.html")))
        total = len(html_files)
        if total == 0:
            logger.warning(f"Không tìm thấy tệp HTML nào tại: {input_dir}")
            return 0

        logger.info(f"Bắt đầu chuyển đổi {total} tệp HTML sang Markdown...")
        success_count = 0

        for idx, file_path in enumerate(html_files, 1):
            out_file = output_dir / f"{file_path.stem}.md"
            if self.convert_file(file_path, out_file):
                success_count += 1

            if idx % 100 == 0 or idx == total:
                logger.info(f"Tiến độ chuyển đổi: {idx}/{total} tệp hoàn tất.")

        logger.info(f"✓ Hoàn tất: Chuyển đổi thành công {success_count}/{total} tệp Markdown.")
        return success_count


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | [%(levelname)s] | %(name)s - %(message)s",
        handlers=[
            logging.FileHandler(get_log_path("html_to_md"), encoding="utf-8", mode="a"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    converter = HTMLConverter()
    converter.convert_all()


if __name__ == "__main__":
    main()