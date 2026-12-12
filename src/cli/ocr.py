"""
Lệnh CLI chạy Tesseract OCR theo lô cho các văn bản PDF scan trong vùng cách ly.

Vai trò trong kiến trúc:
- Không đổi thư mục làm việc (`chdir_to_root=False`) để đường dẫn tương đối truyền
  vào `--input-dir` giữ nguyên đúng ngữ cảnh người gọi, rồi ủy quyền `crawler.ocr_runner.main`.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cli import bootstrap_cli_env
# Giữ nguyên CWD người gọi để đường dẫn tương đối truyền qua --input-dir không bị lệch.
bootstrap_cli_env(chdir_to_root=False)

from crawler.ocr_runner import main


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)