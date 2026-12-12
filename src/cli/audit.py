"""
Lệnh CLI chạy kiểm định chất lượng dữ liệu (Quality Gate) cho shard thô và cụm CSDL.

Vai trò trong kiến trúc:
- Điểm vào dòng lệnh mỏng bọc `quality.crawl_audit.main`, tự nạp biến môi trường
  và `PYTHONPATH` qua `cli.bootstrap_cli_env()` để chạy ổn định từ mọi thư mục.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cli import bootstrap_cli_env
bootstrap_cli_env()

from quality.crawl_audit import main


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)