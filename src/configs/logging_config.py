"""
Trung tâm điều phối hệ thống nhật ký phân cấp của dự án VietLawBERT.

Vai trò trong kiến trúc:
- Thiết lập một Root Logger tập trung xuất `INFO` ra màn hình và gom toàn bộ
  `WARNING`/`ERROR` vào `system_errors.log` theo ngày.
- Cung cấp hàm `get_subsystem_logger(subsystem_name, log_filename)` tách riêng
  namespace theo từng tệp log (`vietlawbert.<subsystem>.<filename>`) để tránh
  lỗi ghi chéo giữa các module cùng phân hệ và triệt tiêu lỗi gắn trùng FileHandler.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from configs.paths import DAILY_LOGS_DIR, ensure_dirs

LOG_FORMAT = "%(asctime)s | [%(levelname)s] | %(name)s [%(filename)s:%(lineno)d] - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_hierarchical_logging() -> None:
    """Khởi tạo Root Logger điều phối tập trung, đóng sạch handler cũ để tránh rò rỉ FD."""
    ensure_dirs()
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # Xuất log INFO trực tiếp ra stdout
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Gom toàn bộ WARNING và ERROR về một tệp chung theo ngày
    error_file = DAILY_LOGS_DIR / "system_errors.log"
    error_file.parent.mkdir(parents=True, exist_ok=True)
    error_handler = logging.FileHandler(str(error_file.resolve()), encoding="utf-8", mode="a")
    error_handler.setLevel(logging.WARNING)
    error_handler.setFormatter(formatter)
    root_logger.addHandler(error_handler)


def get_subsystem_logger(subsystem_name: str, log_filename: Optional[str] = None) -> logging.Logger:
    """Lấy hoặc khởi tạo logger riêng cho từng module thuộc phân hệ.

    Dùng tên đầy đủ `vietlawbert.<subsystem_name>.<log_filename>` giúp các module
    cùng phân hệ không gắn chồng FileHandler và ghi chéo sang tệp log của nhau.
    """
    ensure_dirs()
    file_stem = log_filename or subsystem_name
    logger_name = f"vietlawbert.{subsystem_name}.{file_stem}"
    sub_logger = logging.getLogger(logger_name)
    if sub_logger.level == logging.NOTSET:
        sub_logger.setLevel(logging.INFO)

    target_file = (DAILY_LOGS_DIR / f"{file_stem}.log").resolve()
    target_file.parent.mkdir(parents=True, exist_ok=True)

    has_file_handler = any(
        isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == target_file
        for h in sub_logger.handlers
    )

    if not has_file_handler:
        file_handler = logging.FileHandler(str(target_file), encoding="utf-8", mode="a")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
        sub_logger.addHandler(file_handler)

    sub_logger.propagate = True
    return sub_logger
