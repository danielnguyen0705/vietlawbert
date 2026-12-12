"""
Công cụ MCP thẩm định hiệu lực thời gian của văn bản pháp luật (check_document_status / check_status).

Vai trò trong kiến trúc VietLawBERT (Tầng MCP §V):
- Xác minh tình trạng hiệu lực hiện hành hoặc tại một mốc thời gian lịch sử (`target_date`,
  định dạng YYYY-MM-DD) dựa trên đồ thị quan hệ `THAY_THE`, `BAI_BO`, `SUA_DOI_BO_SUNG`.
- Nếu `target_date` được chỉ định, mọi văn bản thay thế/bãi bỏ/sửa đổi có ngày hiệu lực
  (`effective_from`) muộn hơn `target_date` sẽ được loại khỏi kết luận tại mốc lịch sử đó.
- Chuẩn hóa số hiệu bằng `normalize_doc_number` + `classify_doc_number`, xử lý lỗi có cấu trúc
  và khởi tạo kết nối Neo4j theo cơ chế lười.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional

from pydantic import BaseModel, Field

from configs.global_id import classify_doc_number, normalize_doc_number

_SUPERSEDE = {"THAY_THE", "BAI_BO"}
_AMEND = {"SUA_DOI_BO_SUNG"}
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class CheckStatusInput(BaseModel):
    """Lược đồ đầu vào cho công cụ thẩm định hiệu lực văn bản pháp luật."""

    doc_number: str = Field(..., min_length=1, description="Số hiệu văn bản cần kiểm tra hiệu lực")
    target_date: Optional[str] = Field(
        None,
        description="Mốc thời gian cần xét hiệu lực theo định dạng YYYY-MM-DD (để trống = hiện tại)",
    )


class CheckStatusOutput(BaseModel):
    """Lược đồ đầu ra chuẩn MCP cho kết quả thẩm định hiệu lực."""

    doc_number: str
    normalized_doc_number: str = ""
    status: str  # CON_HIEU_LUC | HET_HIEU_LUC | SUA_DOI | KHONG_XAC_DINH
    superseded_by: Optional[str] = None
    affected_by: List[str] = Field(default_factory=list)
    effective_from: Optional[str] = None
    target_date: Optional[str] = None
    reason: str = ""
    error: Optional[str] = None


def _is_after_target_date(effective_from: str, target_date: Optional[str]) -> bool:
    """Trả về True nếu văn bản tác động chỉ bắt đầu có hiệu lực SAU mốc `target_date`."""
    if not target_date or not effective_from:
        return False
    t_str = target_date.strip()[:10]
    e_str = effective_from.strip()[:10]
    if not (_ISO_DATE_RE.match(t_str) and _ISO_DATE_RE.match(e_str)):
        return False
    return e_str > t_str


def check_document_status(inp: CheckStatusInput, run_query=None) -> CheckStatusOutput:
    """Thẩm định hiệu lực văn bản theo đồ thị quan hệ thời gian.

    Quy tắc:
    - Số hiệu bẩn / không hợp lệ → `KHONG_XAC_DINH`.
    - Có cạnh `THAY_THE` hoặc `BAI_BO` đã phát sinh hiệu lực tính tới `target_date` → `HET_HIEU_LUC`.
    - Có cạnh `SUA_DOI_BO_SUNG` đã phát sinh hiệu lực tính tới `target_date` → `SUA_DOI`.
    - Không có cạnh tác động nào → `CON_HIEU_LUC`.
    """
    status_cls, _ = classify_doc_number(inp.doc_number)
    norm_dn = normalize_doc_number(inp.doc_number)
    if status_cls != "VALID":
        return CheckStatusOutput(
            doc_number=inp.doc_number,
            normalized_doc_number=norm_dn,
            status="KHONG_XAC_DINH",
            target_date=inp.target_date,
            reason="Số hiệu văn bản không hợp lệ hoặc không xác định.",
        )

    query_dn = norm_dn if norm_dn and norm_dn != "N/A" else inp.doc_number.strip()
    try:
        rows = (run_query(doc_number=query_dn) if run_query else []) or []
    except Exception as exc:
        return CheckStatusOutput(
            doc_number=inp.doc_number,
            normalized_doc_number=query_dn,
            status="KHONG_XAC_DINH",
            target_date=inp.target_date,
            reason="Không thể kết nối cơ sở dữ liệu đồ thị để thẩm định hiệu lực.",
            error=str(exc),
        )

    supersede_hits: List[tuple[str, str, str]] = []
    amend_hits: List[tuple[str, str]] = []
    for r in rows:
        rt = str(r.get("rel_type") or "").strip().upper()
        by = str(r.get("by_doc") or r.get("neighbor_doc_number") or "").strip()
        eff_from = str(r.get("effective_from") or "").strip()
        if not rt or not by:
            continue
        # Bỏ qua văn bản chỉ mới có hiệu lực sau mốc thời gian lịch sử người dùng hỏi.
        if _is_after_target_date(eff_from, inp.target_date):
            continue
        if rt in _SUPERSEDE:
            supersede_hits.append((rt, by, eff_from))
        elif rt in _AMEND:
            amend_hits.append((by, eff_from))

    if supersede_hits:
        # Ưu tiên văn bản mới nhất theo effective_from nếu có nhiều văn bản tác động.
        supersede_hits.sort(key=lambda t: t[2], reverse=True)
        rt0, by0, eff0 = supersede_hits[0]
        return CheckStatusOutput(
            doc_number=inp.doc_number,
            normalized_doc_number=query_dn,
            status="HET_HIEU_LUC",
            superseded_by=by0,
            affected_by=[b for _, b, _ in supersede_hits],
            effective_from=eff0 or None,
            target_date=inp.target_date,
            reason=f"Bị {rt0} bởi {by0}" + (f" (từ {eff0})" if eff0 else ""),
        )

    if amend_hits:
        amend_hits.sort(key=lambda t: t[1], reverse=True)
        by0, eff0 = amend_hits[0]
        return CheckStatusOutput(
            doc_number=inp.doc_number,
            normalized_doc_number=query_dn,
            status="SUA_DOI",
            superseded_by=by0,
            affected_by=[b for b, _ in amend_hits],
            effective_from=eff0 or None,
            target_date=inp.target_date,
            reason=f"Được sửa đổi, bổ sung bởi {by0}" + (f" (từ {eff0})" if eff0 else ""),
        )

    return CheckStatusOutput(
        doc_number=inp.doc_number,
        normalized_doc_number=query_dn,
        status="CON_HIEU_LUC",
        target_date=inp.target_date,
        reason="Không ghi nhận văn bản thay thế, bãi bỏ hoặc sửa đổi tính đến mốc xét.",
    )


def register_validator_tools(server: Any, get_neo4j) -> None:
    """Đăng ký công cụ `check_status` lên đối tượng FastMCP với annotation chỉ đọc."""

    def _run(doc_number: str) -> List[dict]:
        client = get_neo4j()
        cypher = (
            "MATCH (d:LawDocument {doc_number: $dn})<-[r:LEGAL_RELATION]-(n:LawDocument) "
            "WHERE toUpper(r.type) IN ['THAY_THE', 'BAI_BO', 'SUA_DOI_BO_SUNG'] "
            "RETURN toUpper(r.type) AS rel_type, "
            "       n.doc_number AS neighbor_doc_number, "
            "       coalesce(n.effective_from, n.issue_date, '') AS effective_from "
            "LIMIT 50"
        )
        with client.driver.session() as sess:
            return [dict(x) for x in sess.run(cypher, dn=doc_number)]

    @server.tool(
        annotations={"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False},
    )
    def check_status(doc_number: str, target_date: Optional[str] = None) -> dict:
        """Kiểm tra tình trạng hiệu lực hiện tại hoặc tại mốc thời gian lịch sử của văn bản pháp luật."""
        inp = CheckStatusInput(doc_number=doc_number, target_date=target_date)
        return check_document_status(inp, _run).model_dump()


def build_server():  # pragma: no cover — chỉ chạy khi khởi động MCP server độc lập
    """Khởi tạo MCP server `legal-validator` với kết nối Neo4j nạp lười."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("legal-validator")
    state: dict[str, Any] = {"neo4j": None}

    def _get_neo4j():
        if state["neo4j"] is None:
            from database.neo4j_client import Neo4jClient

            state["neo4j"] = Neo4jClient()
        return state["neo4j"]

    register_validator_tools(server, _get_neo4j)
    return server


if __name__ == "__main__":  # pragma: no cover
    build_server().run()
