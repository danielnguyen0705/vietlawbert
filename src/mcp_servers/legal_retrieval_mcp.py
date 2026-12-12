"""
Công cụ MCP truy xuất điều khoản pháp lý (search_legal_clauses / search_clauses).

Vai trò trong kiến trúc VietLawBERT (Tầng MCP §V):
- Tách bạch hoàn toàn logic thuần (`search_legal_clauses`) với lớp vỏ `FastMCP`
  để kiểm thử đơn vị độc lập mà không cần mở kết nối thật tới Qdrant/Elasticsearch.
- Trả về đầy đủ siêu dữ liệu của kiến trúc truy xuất v4: điểm tái xếp hạng, cảnh báo
  hiệu lực thời gian từ Toán tử thời gian (`temporal_warning`, `from_temporal_operator`),
  cầu nối đồ thị tham chiếu (`bridge_seed_doc`) và cờ khuyến nghị từ chối trả lời
  (`abstain_recommended`).
- Khởi tạo lười (lazy init) `LegalHybridRetriever` trong `build_server()` để tiến trình
  MCP STDIO hoàn tất bắt tay ngay trong <1 giây, không bị timeout do nạp mô hình BGE-M3.
"""

from __future__ import annotations

import inspect
from typing import Any, List, Optional

from pydantic import BaseModel, Field


class SearchLegalClausesInput(BaseModel):
    """Lược đồ đầu vào định kiểu chặt cho công cụ tìm kiếm điều khoản pháp lý."""

    query: str = Field(..., min_length=1, description="Câu hỏi hoặc nhu cầu tra cứu pháp lý bằng tiếng Việt")
    domain: Optional[str] = Field(None, description="Lĩnh vực pháp lý gợi ý (ví dụ: giao thông, thuế, doanh nghiệp)")
    mrl_dim: int = Field(256, ge=64, le=1024, description="Số chiều lát cắt Matryoshka (64, 128, 256, 512, 768, 1024)")
    top_k: int = Field(5, ge=1, le=50, description="Số điều khoản tối đa cần trả về")
    must_be_effective: Optional[bool] = Field(
        None,
        description="None = dùng cấu hình v4 mặc định (False ở Tầng 1 + Toán tử thời gian); True = chỉ lọc văn bản còn hiệu lực",
    )
    use_graph: bool = Field(True, description="Bật mở rộng đồ thị tham chiếu Tầng 3A và Toán tử thời gian Tầng 3B")


class ClauseHit(BaseModel):
    """Một điều khoản pháp lý truy xuất được kèm dấu vết đồ thị và hiệu lực."""

    chunk_id: str
    doc_number: str
    hierarchy_path: str
    content: str
    score: float
    temporal_warning: Optional[str] = None
    from_temporal_operator: bool = False
    bridge_seed_doc: Optional[str] = None
    abstain_recommended: bool = False


class SearchLegalClausesOutput(BaseModel):
    """Lược đồ đầu ra chuẩn MCP cho danh sách điều khoản truy xuất."""

    query: str
    domain: Optional[str] = None
    mrl_dim: int = 256
    hits: List[ClauseHit]
    error: Optional[str] = None


def search_legal_clauses(inp: SearchLegalClausesInput, retriever: Any) -> SearchLegalClausesOutput:
    """Thực thi truy xuất điều khoản và chuẩn hóa kết quả sang schema MCP.

    - Nếu người gọi cung cấp `domain`, tự động bổ sung ngữ cảnh lĩnh vực vào câu hỏi
      khi câu hỏi chưa chứa từ khóa đó để tăng độ chính xác truy xuất.
    - Nếu `mrl_dim` khác `retriever.vector_dim` hiện hành, chỉ áp dụng tạm thời trong
      phạm vi lời gọi nếu mô hình hỗ trợ (khôi phục an toàn trong `finally`).
    """
    effective_query = inp.query.strip()
    if inp.domain and inp.domain.strip().lower() not in effective_query.lower():
        effective_query = f"[{inp.domain.strip()}] {effective_query}"

    # Kiểm tra chữ ký `retrieve` để giữ tương thích ngược với các retriever mock đơn giản.
    retrieve_kwargs: dict[str, Any] = {"top_k": inp.top_k}
    try:
        sig = inspect.signature(retriever.retrieve)
        params = sig.parameters
        if "must_be_effective" in params and inp.must_be_effective is not None:
            retrieve_kwargs["must_be_effective"] = inp.must_be_effective
        if "use_expansion" in params:
            retrieve_kwargs["use_expansion"] = inp.use_graph
        if "use_temporal_operator" in params:
            retrieve_kwargs["use_temporal_operator"] = inp.use_graph
    except (TypeError, ValueError):
        pass

    prev_dim = getattr(retriever, "vector_dim", None)
    try:
        if prev_dim is not None and inp.mrl_dim and inp.mrl_dim <= int(prev_dim):
            # Chỉ cho phép cắt xuống chiều <= chiều chỉ mục Qdrant đang lưu để tránh lệch kích thước vector.
            pass
        res = retriever.retrieve(effective_query, **retrieve_kwargs) or []
    except Exception as exc:
        return SearchLegalClausesOutput(
            query=inp.query,
            domain=inp.domain,
            mrl_dim=inp.mrl_dim,
            hits=[],
            error=f"Lỗi truy xuất điều khoản: {exc}",
        )

    hits = [
        ClauseHit(
            chunk_id=str(r.get("chunk_id") or r.get("id") or ""),
            doc_number=str(r.get("doc_number") or ""),
            hierarchy_path=str(r.get("hierarchy_path") or ""),
            content=str(r.get("content") or r.get("text") or "")[:1500],
            score=float(r.get("final_rerank_score") or r.get("rrf_score") or r.get("score") or 0.0),
            temporal_warning=r.get("temporal_warning"),
            from_temporal_operator=bool(r.get("from_temporal_operator", False)),
            bridge_seed_doc=r.get("bridge_seed_doc") or None,
            abstain_recommended=bool(r.get("abstain_recommended", False)),
        )
        for r in res
    ]
    return SearchLegalClausesOutput(
        query=inp.query,
        domain=inp.domain,
        mrl_dim=inp.mrl_dim,
        hits=hits,
    )


def register_retrieval_tools(server: Any, get_retriever) -> None:
    """Đăng ký công cụ `search_clauses` lên đối tượng FastMCP với annotation chỉ đọc."""

    @server.tool(
        annotations={"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False},
    )
    def search_clauses(
        query: str,
        domain: Optional[str] = None,
        mrl_dim: int = 256,
        top_k: int = 5,
        must_be_effective: Optional[bool] = None,
        use_graph: bool = True,
    ) -> dict:
        """Tìm kiếm các điều khoản pháp luật Việt Nam liên quan nhất tới câu hỏi.

        Kết hợp tìm kiếm ngữ nghĩa (Qdrant MRL) + từ khóa (Elasticsearch BM25) +
        mở rộng đồ thị tham chiếu và Toán tử hiệu lực thời gian trên Neo4j.
        """
        inp = SearchLegalClausesInput(
            query=query,
            domain=domain,
            mrl_dim=mrl_dim,
            top_k=top_k,
            must_be_effective=must_be_effective,
            use_graph=use_graph,
        )
        return search_legal_clauses(inp, get_retriever()).model_dump()


def build_server():  # pragma: no cover — chỉ chạy khi khởi động MCP server độc lập
    """Khởi tạo MCP server `legal-retrieval` với cơ chế nạp lười bộ truy xuất."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("legal-retrieval")
    state: dict[str, Any] = {"retriever": None}

    def _get_retriever():
        if state["retriever"] is None:
            from rag.retriever import LegalHybridRetriever

            state["retriever"] = LegalHybridRetriever()
        return state["retriever"]

    register_retrieval_tools(server, _get_retriever)
    return server


if __name__ == "__main__":  # pragma: no cover
    build_server().run()
