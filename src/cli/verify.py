"""
Lệnh CLI đối soát toàn vẹn dữ liệu đầu cuối giữa các kho lưu trữ (Lineage Verification).

Vai trò trong kiến trúc:
- Gọi `quality.pipeline_verifier.main` để đối chiếu tập mã văn bản và phân đoạn giữa
  Canonical Shards, Neo4j HIN, Qdrant Vector và Elasticsearch Index, giúp phát hiện
  lệch dữ liệu trước khi chạy huấn luyện hoặc đánh giá.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cli import bootstrap_cli_env
bootstrap_cli_env()

from quality.pipeline_verifier import main


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)