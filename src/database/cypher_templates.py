"""
cypher_templates.py — Thư viện truy vấn Cypher chuẩn hóa cho Mạng thông tin dị thể (HIN) trên Neo4j 5+.

Vai trò trong kiến trúc:
    Tập trung toàn bộ câu lệnh Cypher cho 3 tác vụ chính:
    1. Mở rộng hàng xóm bổ trợ sạch có kiểm soát nút siêu bậc (`GET_TYPED_REFERENCE_NEIGHBORS_BATCH`):
       lọc loại quan hệ ngay trong Neo4j trước `LIMIT` để 436.696 cạnh `CAN_CU_BAN_HANH`
       không làm tràn mất các cạnh `QUY_DINH_CHI_TIET_HUONG_DAN` và `DAN_CHIEU`.
    2. Toán tử thời gian tất định (`GET_TEMPORAL_REPLACEMENTS_BATCH`): truy vết hàng loạt
       các cạnh `THAY_THE`, `BAI_BO`, `SUA_DOI_BO_SUNG` cho danh sách Top-K chỉ trong 1 vòng gọi DB.
    3. Khai phá mẫu huấn luyện GG-SLM và truy vết phả hệ/tác động dây chuyền cho MCP.
"""

from typing import Tuple, Dict, Any

# ==============================================================================
# Kịch bản 1: Truy vết Căn cứ Ban hành (Hierarchical Root Tracing)
# ==============================================================================
TRACE_HIERARCHICAL_ROOT = """
MATCH path = (sub_doc:LawDocument {doc_id: $doc_id})<-[:LEGAL_RELATION*1..3]-(root_doc:LawDocument)
WHERE ALL(r IN relationships(path) WHERE toUpper(r.type) IN ["CAN_CU_BAN_HANH", "CAN_CU"])
RETURN [node IN nodes(path) | coalesce(node.doc_number, node.title, node.doc_id)] AS Hierarchical_Chain,
       [node IN nodes(path) | node.doc_id] AS Hierarchical_IDs,
       length(path) AS Depth
ORDER BY Depth DESC
"""

# ==============================================================================
# Kịch bản 2: Hiệu ứng Domino Hủy bỏ Hiệu lực (Temporal Cascade Impact)
# ==============================================================================
FIND_CASCADE_IMPACT = """
MATCH (luat_moi:LawDocument)-[r:LEGAL_RELATION]->(luat_cu:LawDocument)
WHERE toUpper(r.type) IN ["THAY_THE", "BAI_BO", "SUA_DOI_BO_SUNG", "SUA_DOI", "BO_SUNG"]
OPTIONAL MATCH (affected_doc:LawDocument)-[r_aff:LEGAL_RELATION]->(luat_cu)
WHERE toUpper(r_aff.type) IN ["HUONG_DAN_CHI_TIET", "HUONG_DAN", "DAN_CHIEU"]
RETURN coalesce(luat_moi.doc_number, luat_moi.title, luat_moi.doc_id) AS Replacement_Doc,
       luat_moi.doc_id AS Replacement_Doc_ID,
       r.type AS Impact_Type,
       coalesce(luat_cu.doc_number, luat_cu.title, luat_cu.doc_id) AS Target_Doc,
       luat_cu.doc_id AS Target_Doc_ID,
       collect(DISTINCT coalesce(affected_doc.doc_number, affected_doc.title, affected_doc.doc_id)) AS At_Risk_Documents,
       count(DISTINCT affected_doc) AS Total_Affected_Count
ORDER BY Total_Affected_Count DESC
LIMIT $limit
"""

# Tra neighbor theo doc_number (giữ tương thích ngược cho caller cũ).
GET_NEIGHBORS_BY_DOCNUM = """
MATCH (d:LawDocument {doc_number: $doc_number})-[r:LEGAL_RELATION]-(n:LawDocument)
RETURN DISTINCT r.type AS rel_type, n.doc_number AS neighbor_doc_number
LIMIT $limit
"""

# Mở rộng hàng xóm BỔ TRỢ SẠCH theo lô (1 truy vấn duy nhất cho toàn bộ hạt giống):
# - Lọc loại cạnh NGAY TRONG CYPHER (loại CAN_CU_BAN_HANH và quan hệ thời gian) trước khi LIMIT.
# - Tính bậc nút hàng xóm (neighbor_degree) và loại nút siêu bậc (> max_hub_degree) để chống trôi truy vấn.
# - Sắp xếp tất định theo độ ưu tiên cạnh (hướng dẫn/quy định chi tiết -> dẫn chiếu -> giải thích) và bậc tăng dần.
GET_TYPED_REFERENCE_NEIGHBORS_BATCH = """
UNWIND $doc_numbers AS seed_dn
MATCH (d:LawDocument {doc_number: seed_dn})-[r:LEGAL_RELATION]-(n:LawDocument)
WHERE toUpper(r.type) IN $rel_types
  AND n.doc_number IS NOT NULL
  AND n.doc_number <> 'N/A'
  AND n.doc_number <> seed_dn
WITH seed_dn, toUpper(r.type) AS rel_type, n,
     COUNT { (n)-[:LEGAL_RELATION]-() } AS neighbor_degree
WHERE neighbor_degree <= $max_hub_degree
WITH seed_dn, rel_type, n.doc_number AS neighbor_doc_number,
     coalesce(n.title, '') AS neighbor_title,
     neighbor_degree,
     CASE rel_type
       WHEN 'QUY_DINH_CHI_TIET_HUONG_DAN' THEN 1
       WHEN 'HUONG_DAN_AP_DUNG' THEN 1
       WHEN 'DAN_CHIEU' THEN 2
       WHEN 'GIAI_THICH' THEN 3
       ELSE 4
     END AS edge_priority
ORDER BY edge_priority ASC, neighbor_degree ASC, neighbor_doc_number ASC
RETURN DISTINCT seed_dn, rel_type, neighbor_doc_number, neighbor_title, neighbor_degree, edge_priority
LIMIT $limit
"""

# Toán tử thời gian tất định theo lô (1 truy vấn duy nhất cho Top-K):
# Với mỗi văn bản ứng viên A, tìm văn bản B có cạnh (B)-[THAY_THE | BAI_BO | SUA_DOI_BO_SUNG]->(A)
# để kéo thẳng văn bản hiện hành B vào ngữ cảnh kèm trạng thái hiệu lực mà không làm trôi điểm RRF.
GET_TEMPORAL_REPLACEMENTS_BATCH = """
UNWIND $doc_numbers AS target_dn
MATCH (b:LawDocument)-[r:LEGAL_RELATION]->(a:LawDocument {doc_number: target_dn})
WHERE toUpper(r.type) IN ['THAY_THE', 'BAI_BO', 'SUA_DOI_BO_SUNG']
  AND b.doc_number IS NOT NULL
  AND b.doc_number <> 'N/A'
  AND b.doc_number <> target_dn
RETURN DISTINCT target_dn,
       b.doc_number AS replacement_doc_number,
       toUpper(r.type) AS rel_type,
       coalesce(b.title, '') AS replacement_title,
       coalesce(b.status, '') AS replacement_status,
       coalesce(b.effective_date, b.issue_date, '') AS effective_from,
       coalesce(b.has_full_text, true) AS replacement_has_full_text
ORDER BY effective_from DESC, replacement_doc_number ASC
LIMIT $limit
"""

# ==============================================================================
# Kịch bản 3: Mở rộng Đồ thị 1-hop xung quanh Văn bản (Graph Context Expansion)
# ==============================================================================
GET_NEIGHBORS = """
MATCH (d:LawDocument {doc_id: $doc_id})-[r:LEGAL_RELATION]-(n:LawDocument)
RETURN r.type AS rel_type,
       n.doc_id AS neighbor_id,
       coalesce(n.doc_number, "N/A") AS neighbor_doc_number,
       coalesce(n.title, "") AS neighbor_title
LIMIT $limit
"""

# ==============================================================================
# Kịch bản 4: Khai phá Cặp Dương Cấp Điều luật (Intra-Article Positive Pairs)
# ==============================================================================
GET_INTRA_ARTICLE_PAIRS = """
MATCH (a:Article)-[:HAS_CHUNK]->(c1:Chunk)
MATCH (a)-[:HAS_CHUNK]->(c2:Chunk)
WHERE elementId(c1) < elementId(c2)
RETURN c1.chunk_id AS a_id,
       coalesce(c1.content, c1.text, "") AS a_text,
       c2.chunk_id AS p_id,
       coalesce(c2.content, c2.text, "") AS p_text,
       coalesce(c1.macro_label, a.macro_label, "CHUNG") AS hierarchy_label
LIMIT $limit
"""

# ==============================================================================
# Kịch bản 5: Khai phá Bộ ba Mẫu khó HIN-Guided Contrastive Triplet
# ==============================================================================
HIN_TRIPLET_MINING = """
MATCH (d_anchor:LawDocument)-[r:LEGAL_RELATION]->(d_pos:LawDocument)
MATCH (d_anchor)-[:HAS_CHUNK]->(ck_anchor:Chunk)
WITH d_anchor, d_pos, ck_anchor
LIMIT $limit
MATCH (d_pos)-[:HAS_CHUNK]->(ck_pos:Chunk)
WITH d_anchor, d_pos, ck_anchor, ck_pos
LIMIT $limit
MATCH (d_neg:LawDocument)-[:HAS_CHUNK]->(ck_neg:Chunk)
WHERE ck_neg.macro_label = ck_anchor.macro_label
  AND d_neg.doc_id <> d_anchor.doc_id 
  AND d_neg.doc_id <> d_pos.doc_id
  AND NOT (d_anchor)-[:LEGAL_RELATION]-(d_neg)
RETURN ck_anchor.chunk_id AS anchor_id,
       coalesce(ck_anchor.content, ck_anchor.text, "") AS anchor_text,
       ck_pos.chunk_id AS positive_id,
       coalesce(ck_pos.content, ck_pos.text, "") AS positive_text,
       ck_neg.chunk_id AS negative_id,
       coalesce(ck_neg.content, ck_neg.text, "") AS negative_text,
       ck_anchor.macro_label AS hierarchy_label
LIMIT $limit
"""


def get_trace_hierarchical_root(doc_id: str) -> Tuple[str, Dict[str, Any]]:
    return TRACE_HIERARCHICAL_ROOT, {"doc_id": str(doc_id)}


def get_find_cascade_impact(limit: int = 50) -> Tuple[str, Dict[str, Any]]:
    return FIND_CASCADE_IMPACT, {"limit": int(limit)}


def get_neighbors(doc_id: str, limit: int = 50) -> Tuple[str, Dict[str, Any]]:
    return GET_NEIGHBORS, {"doc_id": str(doc_id), "limit": int(limit)}


def get_intra_article_pairs(limit: int = 25000) -> Tuple[str, Dict[str, Any]]:
    return GET_INTRA_ARTICLE_PAIRS, {"limit": int(limit)}


def get_hin_triplets(limit: int = 10000) -> Tuple[str, Dict[str, Any]]:
    return HIN_TRIPLET_MINING, {"limit": int(limit)}