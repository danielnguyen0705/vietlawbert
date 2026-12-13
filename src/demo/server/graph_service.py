# -*- coding: utf-8 -*-
"""
Dịch vụ dữ liệu Đồ thị Tri thức Pháp lý (HIN) cho ứng dụng Web Demo VietLawBERT.

Liên kết kiến trúc:
- Đọc mặc định từ bản trích xuất chuẩn hóa `outputs/artifacts/hin_demo_subgraph.json`
  (650 văn bản cốt lõi, 1.805 cạnh quan hệ thật, 12 cụm cộng đồng GraphRAG) giúp giao diện
  chạy tức thời trên mọi hệ điều hành mà không cần khởi động Docker/Neo4j.
- Cung cấp hàm tải có bộ nhớ đệm (in-memory cache) và hỗ trợ tra cứu chi tiết từng nút
  qua `src/demo/app.py` (`/api/graph`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from demo.config import REPO_ROOT


DEFAULT_GRAPH_SNAPSHOT = REPO_ROOT / "outputs" / "artifacts" / "hin_demo_subgraph.json"
DEFAULT_STATS_SNAPSHOT = REPO_ROOT / "outputs" / "artifacts" / "hin_stats.json"

_cached_graph: Optional[Dict[str, Any]] = None


def load_graph_snapshot(path: Optional[Path] = None, force_reload: bool = False) -> Dict[str, Any]:
    """Đọc dữ liệu đồ thị HIN đã phân cụm từ tệp JSON cục bộ."""
    global _cached_graph
    if _cached_graph is not None and not force_reload and path is None:
        return _cached_graph

    target = Path(path) if path is not None else DEFAULT_GRAPH_SNAPSHOT
    if not target.exists():
        return {"nodes": [], "links": [], "clusters": [], "meta": {"error": f"Không tìm thấy {target}"}}

    data = json.loads(target.read_text(encoding="utf-8"))
    meta: Dict[str, Any] = {
        "source": str(target.relative_to(REPO_ROOT)) if target.is_relative_to(REPO_ROOT) else str(target),
        "node_count": len(data.get("nodes", [])),
        "link_count": len(data.get("links", [])),
        "cluster_count": len(data.get("clusters", [])),
    }
    if DEFAULT_STATS_SNAPSHOT.exists():
        try:
            stats = json.loads(DEFAULT_STATS_SNAPSHOT.read_text(encoding="utf-8"))
            meta["corpus_total_nodes"] = sum(int(x.get("count", 0)) for x in stats.get("doc_types", []))
            meta["corpus_total_edges"] = sum(int(x.get("count", 0)) for x in stats.get("relations", []))
        except Exception:
            pass

    payload = {
        "nodes": data.get("nodes", []),
        "links": data.get("links", []),
        "clusters": data.get("clusters", []),
        "meta": meta,
    }
    if path is None:
        _cached_graph = payload
    return payload
