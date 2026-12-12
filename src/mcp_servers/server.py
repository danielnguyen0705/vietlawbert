"""
Cổng MCP hợp nhất cho toàn hệ thống VietLawBERT (`python -m mcp_servers.server`).

Thay vì phải cấu hình 3 tiến trình STDIO riêng lẻ cho từng nhóm công cụ, module này
gom toàn bộ 3 công cụ cốt lõi (`search_clauses`, `trace_lineage`, `check_status`) vào
một máy chủ `FastMCP("vietlawbert")` duy nhất, dùng chung tài nguyên kết nối nạp lười
(`LegalHybridRetriever` và `Neo4jClient`) để tối ưu bộ nhớ và khởi động tức thì.
"""

from __future__ import annotations

from typing import Any

from mcp_servers.legal_graph_mcp import register_graph_tools
from mcp_servers.legal_retrieval_mcp import register_retrieval_tools
from mcp_servers.legal_validator_mcp import register_validator_tools


def build_unified_server():  # pragma: no cover — khởi chạy MCP runtime thật
    """Khởi tạo máy chủ FastMCP hợp nhất đăng ký đủ 3 nhóm công cụ pháp lý."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("vietlawbert")
    shared: dict[str, Any] = {"retriever": None, "neo4j": None}

    def _get_retriever():
        if shared["retriever"] is None:
            from rag.retriever import LegalHybridRetriever

            shared["retriever"] = LegalHybridRetriever()
        return shared["retriever"]

    def _get_neo4j():
        if shared["neo4j"] is None:
            from database.neo4j_client import Neo4jClient

            shared["neo4j"] = Neo4jClient()
        return shared["neo4j"]

    register_retrieval_tools(server, _get_retriever)
    register_graph_tools(server, _get_neo4j)
    register_validator_tools(server, _get_neo4j)
    return server


if __name__ == "__main__":  # pragma: no cover
    build_unified_server().run()
