"""
Công cụ MCP truy vết phả hệ và quan hệ văn bản pháp luật (trace_legal_lineage / trace_lineage).

Vai trò trong kiến trúc VietLawBERT (Tầng MCP §V):
- Cho phép tác nhân AI truy vết mạng lưới quan hệ pháp lý (hướng dẫn thi hành, dẫn chiếu,
  thay thế, sửa đổi, bãi bỏ) quanh một số hiệu văn bản trên đồ thị HIN (Neo4j).
- Hỗ trợ duyệt đa bước từ 1 đến 3 bước (`max_hops`), lọc loại quan hệ tùy chọn (`rel_types`)
  và mặc định loại bỏ cạnh siêu bậc `CAN_CU_BAN_HANH` khi `exclude_hubs=True` để kết quả
  trả về cô đọng, không bị ngập nhiễu.
- Chuẩn hóa số hiệu văn bản đầu vào bằng `normalize_doc_number` và khởi tạo kết nối Neo4j
  theo cơ chế lười (lazy init) nhằm đảm bảo thời gian khởi động MCP STDIO tức thì.
"""

from __future__ import annotations

from collections import deque
from typing import Any, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

from configs.global_id import normalize_doc_number


class TraceLineageInput(BaseModel):
    """Lược đồ đầu vào cho công cụ truy vết phả hệ văn bản trên đồ thị HIN."""

    doc_number: str = Field(..., min_length=1, description="Số hiệu văn bản gốc cần truy phả hệ (ví dụ: 100/2019/NĐ-CP)")
    max_hops: int = Field(1, ge=1, le=3, description="Số bước duyệt tối đa trên đồ thị (1 đến 3)")
    rel_types: Optional[List[str]] = Field(
        None,
        description="Danh sách loại quan hệ muốn lọc (để trống sẽ lấy tất cả trừ cạnh hub nếu exclude_hubs=True)",
    )
    exclude_hubs: bool = Field(
        True,
        description="Loại bỏ cạnh CAN_CU_BAN_HANH bậc siêu cao để tránh ngập ngữ cảnh",
    )
    limit: int = Field(50, ge=1, le=200, description="Số cạnh quan hệ tối đa trả về")


class LegalRelation(BaseModel):
    """Một cạnh quan hệ pháp lý giữa hai văn bản cùng khoảng cách bước nhảy."""

    source_doc_number: str = ""
    rel_type: str
    neighbor_doc_number: str
    direction: str  # 'out' (văn bản nguồn -> đích) | 'in' (láng giềng -> văn bản nguồn)
    hop: int = 1


class TraceLineageOutput(BaseModel):
    """Lược đồ đầu ra chuẩn MCP cho kết quả truy vết phả hệ."""

    doc_number: str
    normalized_doc_number: str
    max_hops: int = 1
    relations: List[LegalRelation]
    error: Optional[str] = None


def trace_legal_lineage(inp: TraceLineageInput, run_query) -> TraceLineageOutput:
    """Thực thi duyệt đồ thị BFS từ 1 đến `inp.max_hops` bước bằng hàm `run_query`.

    `run_query(doc_number=...)` trả về danh sách dict `{rel_type, neighbor_doc_number, direction}`.
    Hàm tự động khử trùng cạnh và chống chu trình khi duyệt nhiều bước.
    """
    norm_root = normalize_doc_number(inp.doc_number)
    query_root = norm_root if norm_root and norm_root != "N/A" else inp.doc_number.strip()
    allowed_types = {t.strip().upper() for t in (inp.rel_types or []) if t and t.strip()}

    visited_docs: Set[str] = {query_root}
    seen_edges: Set[Tuple[str, str, str, str]] = set()
    queue: deque[Tuple[str, int]] = deque([(query_root, 1)])
    collected: List[LegalRelation] = []

    try:
        while queue and len(collected) < inp.limit:
            current_doc, hop = queue.popleft()
            rows = run_query(doc_number=current_doc) or []
            for r in rows:
                rt = str(r.get("rel_type") or "").strip().upper()
                ndn = str(r.get("neighbor_doc_number") or "").strip()
                direction = str(r.get("direction") or "out").strip().lower()
                if not rt or not ndn or ndn == "N/A":
                    continue
                if inp.exclude_hubs and not allowed_types and rt == "CAN_CU_BAN_HANH":
                    continue
                if allowed_types and rt not in allowed_types:
                    continue

                edge_key = (current_doc, rt, ndn, direction)
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)

                collected.append(
                    LegalRelation(
                        source_doc_number=current_doc,
                        rel_type=rt,
                        neighbor_doc_number=ndn,
                        direction=direction,
                        hop=hop,
                    )
                )
                if len(collected) >= inp.limit:
                    break

                if hop < inp.max_hops and ndn not in visited_docs:
                    visited_docs.add(ndn)
                    queue.append((ndn, hop + 1))
    except Exception as exc:
        return TraceLineageOutput(
            doc_number=inp.doc_number,
            normalized_doc_number=query_root,
            max_hops=inp.max_hops,
            relations=collected,
            error=f"Lỗi truy vấn đồ thị Neo4j: {exc}",
        )

    return TraceLineageOutput(
        doc_number=inp.doc_number,
        normalized_doc_number=query_root,
        max_hops=inp.max_hops,
        relations=collected,
    )


def register_graph_tools(server: Any, get_neo4j) -> None:
    """Đăng ký công cụ `trace_lineage` lên đối tượng FastMCP với annotation chỉ đọc."""

    def _run(doc_number: str) -> List[dict]:
        client = get_neo4j()
        cypher = (
            "MATCH (d:LawDocument {doc_number: $dn})-[r:LEGAL_RELATION]-(n:LawDocument) "
            "WHERE n.doc_number IS NOT NULL AND n.doc_number <> 'N/A' "
            "RETURN toUpper(r.type) AS rel_type, n.doc_number AS neighbor_doc_number, "
            "CASE WHEN startNode(r) = d THEN 'out' ELSE 'in' END AS direction "
            "LIMIT 200"
        )
        with client.driver.session() as sess:
            return [dict(x) for x in sess.run(cypher, dn=doc_number)]

    @server.tool(
        annotations={"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False},
    )
    def trace_lineage(
        doc_number: str,
        max_hops: int = 1,
        rel_types: Optional[List[str]] = None,
        exclude_hubs: bool = True,
        limit: int = 50,
    ) -> dict:
        """Truy vết phả hệ và quan hệ pháp lý quanh một văn bản trên đồ thị HIN (Neo4j).

        Hỗ trợ duyệt từ 1 đến 3 bước nhảy, lọc theo loại quan hệ và mặc định bỏ cạnh hub
        `CAN_CU_BAN_HANH` để giữ kết quả sắc nét.
        """
        inp = TraceLineageInput(
            doc_number=doc_number,
            max_hops=max_hops,
            rel_types=rel_types,
            exclude_hubs=exclude_hubs,
            limit=limit,
        )
        return trace_legal_lineage(inp, _run).model_dump()


def build_server():  # pragma: no cover — chỉ chạy khi khởi động MCP server độc lập
    """Khởi tạo MCP server `legal-graph` với kết nối Neo4j nạp lười."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("legal-graph")
    state: dict[str, Any] = {"neo4j": None}

    def _get_neo4j():
        if state["neo4j"] is None:
            from database.neo4j_client import Neo4jClient

            state["neo4j"] = Neo4jClient()
        return state["neo4j"]

    register_graph_tools(server, _get_neo4j)
    return server


if __name__ == "__main__":  # pragma: no cover
    build_server().run()
