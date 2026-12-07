"""
build_hin_graph.py - Động cơ nạp dữ liệu Heterogeneous Information Network (HIN) vào Neo4j.
Ánh xạ đồng bộ cấu trúc 3 tầng: LawDocument -> Article -> Chunk và 22 quan hệ liên văn bản.
Tự động khởi tạo Constraints & Indices và nạp quan hệ từ pipeline ontology chuẩn hóa.
"""

from __future__ import annotations

import re
import json
import gzip
import logging
from configs.logging_config import get_subsystem_logger
import argparse
import collections
from pathlib import Path
from typing import List, Dict, Any, Optional, Set

from configs.config import config
from database.neo4j_client import Neo4jClient
from preprocess.ast_parser import HybridASTParser

logging.basicConfig(level=logging.INFO, format="%(asctime)s | [%(levelname)s] | %(message)s")
logger = get_subsystem_logger("database", "build_hin_graph")

HIN_CHECKPOINT_FILE = config.STORAGE_ROOT / ".hin_graph_checkpoint.json"


def load_hin_checkpoint() -> Set[str]:
    if HIN_CHECKPOINT_FILE.exists():
        try:
            with open(HIN_CHECKPOINT_FILE, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()


def save_hin_checkpoint(completed: Set[str]) -> None:
    try:
        tmp = HIN_CHECKPOINT_FILE.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(completed), f, ensure_ascii=False, indent=2)
        tmp.replace(HIN_CHECKPOINT_FILE)
    except Exception as exc:
        logger.warning("Không thể lưu HIN checkpoint: %s", exc)


from configs.global_id import (canonical_doc_id, resolve_target_id, doc_type_and_rank,
                               compute_record_doc_id, is_collision_prone, _record_fields)


class HINGraphBuilder:
    def __init__(self, neo4j_client: Optional[Neo4jClient] = None):
        self.client = neo4j_client or Neo4jClient()
        self.parser = HybridASTParser()
        self._edge_ontology = self._load_edge_ontology()
        self._rel_type_counter = collections.Counter()
        # Neo4jClient đã tự động khởi tạo constraints trong hàm khởi tạo của nó

    @staticmethod
    def _load_edge_ontology() -> Dict[tuple, str]:
        """Nạp bản đồ (group, key) -> edge_type từ crawler/system_ontology_map.json (nguồn sự thật duy nhất)."""
        mapping: Dict[tuple, str] = {}
        onto_path = Path(__file__).resolve().parent.parent / "crawler" / "system_ontology_map.json"
        try:
            with open(onto_path, "r", encoding="utf-8") as fo:
                data = json.load(fo)
            for group_name in ["documentNamesByType", "documentNamesBySource"]:
                for raw_key, edge_type in (data.get(group_name) or {}).items():
                    mapping[(group_name, str(raw_key))] = str(edge_type)
        except Exception as exc:
            logger.warning("Không nạp được system_ontology_map.json: %s", exc)
        return mapping

    def ingest_documents_batch(self, docs: List[Dict[str, Any]], batch_size: int = 500) -> int:
        """Nạp các nút Văn bản pháp luật."""
        cypher = """
        UNWIND $batch AS doc
        MERGE (d:LawDocument {doc_id: doc.doc_id})
        SET d.doc_number = doc.doc_number,
            d.title = doc.title,
            d.effective_date = doc.effective_date,
            d.status = doc.status,
            d.org = doc.org,
            d.signer = doc.signer,
            d.signer_title = doc.signer_title,
            d.issue_date = doc.issue_date,
            d.doc_type = doc.doc_type,
            d.legal_rank = doc.legal_rank,
            d.version = doc.version,
            d.canonical_group = doc.canonical_group
        """
        return self.client.execute_batch(cypher, docs, batch_size=batch_size)

    def ingest_ast_hierarchy_batch(self, chunks: List[Dict[str, Any]], batch_size: int = 1000) -> int:
        """Nạp cấu trúc phân cấp: (LawDocument) -> [:HAS_ARTICLE] -> (Article) -> [:HAS_CHUNK] -> (Chunk)."""
        cypher = """
        UNWIND $batch AS ch
        MERGE (c:Chunk {chunk_id: ch.chunk_id})
        SET c.hierarchy_path = ch.hierarchy_path,
            c.macro_label = ch.macro_label,
            c.content = ch.text,
            c.doc_id = ch.doc_id

        WITH c, ch
        MERGE (d:LawDocument {doc_id: ch.doc_id})
        MERGE (d)-[:HAS_CHUNK]->(c)

        WITH c, ch, d
        WHERE ch.article_id IS NOT NULL AND ch.article_id <> ''
        MERGE (a:Article {article_id: ch.article_id})
        SET a.doc_id = ch.doc_id,
            a.article_num = ch.article_num,
            a.macro_label = ch.macro_label
        MERGE (d)-[:HAS_ARTICLE]->(a)
        MERGE (a)-[:HAS_CHUNK]->(c)
        """
        return self.client.execute_batch(cypher, chunks, batch_size=batch_size)

    def ingest_legal_relations_batch(self, relations: List[Dict[str, Any]], batch_size: int = 1000) -> int:
        """Nạp 22 loại quan hệ pháp lý liên văn bản có định danh r.type."""
        cypher = """
        UNWIND $batch AS rel
        MERGE (src:LawDocument {doc_id: rel.source_id})
        MERGE (tgt:LawDocument {doc_id: rel.target_id})
        MERGE (src)-[r:LEGAL_RELATION {type: rel.relation_type}]->(tgt)
        SET r.updated_at = timestamp()
        """
        return self.client.execute_batch(cypher, relations, batch_size=batch_size)

    def _scan_id_map(self, file_path: Path, vbhn_acc: Optional[Dict[str, tuple]] = None) -> Dict[str, str]:
        """Lượt 1: dựng map crawler_id -> doc_number (để canonical hóa đầu ĐÍCH của quan hệ).
        Nếu truyền vbhn_acc: tích lũy {slug: (sign_date, doc_id)} giữ bản NGÀY KÝ LỚN NHẤT cho các
        số hiệu lặp (VBHN) — dùng để resolve cạnh về bản mới nhất TOÀN CỤC."""
        op = gzip.open(file_path, "rt", encoding="utf-8") if file_path.suffix == ".gz" else open(file_path, "r", encoding="utf-8")
        m: Dict[str, str] = {}
        with op as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    it = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cid = str(it.get("doc_id") or it.get("item_id") or "").strip()
                md = it.get("metadata_detail") or {}; ma = it.get("metadata_api") or {}
                dn = str(it.get("doc_number") or md.get("docNum") or ma.get("docNum") or "").strip()
                if cid and dn:
                    m[cid] = dn
                if vbhn_acc is not None and dn and is_collision_prone(dn):
                    did = compute_record_doc_id(it)
                    if did:
                        _, sign, _ = _record_fields(it)
                        slug = did.rsplit("-", 1)[0]
                        prev = vbhn_acc.get(slug)
                        if prev is None or str(sign) > str(prev[0]):   # ISO date so sánh chuỗi là đủ
                            vbhn_acc[slug] = (sign, did)
        logger.info("Khóa toàn cục: quét %d ánh xạ crawler_id→doc_number.", len(m))
        return m

    def build_from_stream(self, file_path: Path, parse_chunks: bool = True,
                          id_map: Optional[Dict[str, str]] = None,
                          latest_vbhn: Optional[Dict[str, str]] = None) -> None:
        logger.info("Đang nạp dữ liệu đồ thị từ tệp: %s...", file_path.name)
        # Dùng map TOÀN CỤC (mọi shard) nếu được truyền; nếu không, quét riêng file này.
        if id_map is not None:
            self._id_map = id_map
            self._latest_vbhn = latest_vbhn or {}
        else:
            _acc: Dict[str, tuple] = {}
            self._id_map = self._scan_id_map(file_path, vbhn_acc=_acc)
            self._latest_vbhn = {slug: did for slug, (sign, did) in _acc.items()}
        opener = gzip.open(file_path, "rt", encoding="utf-8") if file_path.suffix == ".gz" else open(file_path, "r", encoding="utf-8")

        docs_buffer: List[Dict[str, Any]] = []
        relations_buffer: List[Dict[str, Any]] = []
        chunks_buffer: List[Dict[str, Any]] = []

        with opener as f:
            for line in f:
                clean_line = line.strip()
                if not clean_line:
                    continue
                try:
                    item = json.loads(clean_line)
                except json.JSONDecodeError:
                    continue

                # Chỉ nạp bản ghi nội dung HỢP LỆ vào graph; bỏ EMPTY/OCR_PENDING và file .quarantine
                # (nếu không graph dính node rác + nạp trùng). OCR-rescued được đặt html_status=VALID.
                if str(item.get("html_status") or "") != "VALID":
                    continue

                meta_detail = item.get("metadata_detail") or {}
                meta_api = item.get("metadata_api") or {}

                doc_number = str(
                    item.get("doc_number")
                    or meta_detail.get("docNum")
                    or meta_api.get("docNum")
                    or "N/A"
                )
                _crawler_id = str(item.get("doc_id") or item.get("item_id") or "")
                # KHÓA TOÀN CỤC: doc_id tất định từ bản ghi (có version cho VBHN; hàm DÙNG CHUNG với ingest).
                doc_id = compute_record_doc_id(item) or _crawler_id or "UNKNOWN"
                title = str(item.get("title") or meta_detail.get("title") or meta_api.get("title") or "")
                effective_date = str(
                    item.get("effective_date") or meta_detail.get("effFrom") or meta_api.get("effFrom") or ""
                )
                status_raw = str(
                    item.get("status")
                    or (meta_detail.get("effStatus") or {}).get("name")
                    or (meta_api.get("effStatus") or {}).get("name")
                    or "Còn hiệu lực"
                )
                org = str(
                    item.get("co_quan")
                    or meta_detail.get("agencyName")
                    or meta_api.get("agencyName")
                    or "N/A"
                )

                _doc_type, _legal_rank = doc_type_and_rank(doc_number, title)
                _is_vbhn = is_collision_prone(doc_number)
                _, _sign, _ = _record_fields(item)
                # Người ký (thuộc tính hành chính của node VanBanPhapLuat) — từ documentIssues[0].
                _issues = meta_detail.get("documentIssues") or []
                _first_issue = _issues[0] if isinstance(_issues, list) and _issues else {}
                _clean_sp = lambda s: re.sub(r"\s+", " ", str(s or "")).strip()   # gộp space thừa
                metadata = {
                    "doc_id": doc_id,
                    "doc_number": doc_number,
                    "doc_type": _doc_type,
                    "legal_rank": _legal_rank,
                    "title": title,
                    "effective_date": effective_date,
                    "status": status_raw,
                    "org": org,
                    "signer": _clean_sp(_first_issue.get("personName")),          # NGƯỜI KÝ
                    "signer_title": _clean_sp(_first_issue.get("jobTitleName")),   # chức danh người ký
                    "issue_date": str(meta_detail.get("issueDate") or meta_api.get("issueDate") or ""),
                    "version": _sign if _is_vbhn else "",                       # ngày ký (bản VBHN)
                    "canonical_group": (doc_id.rsplit("-", 1)[0] if _is_vbhn else ""),  # slug gom các bản cùng số hiệu
                }
                docs_buffer.append(metadata)

                # Trích xuất quan hệ ontology đã chuẩn hóa
                if item.get("relationships") and isinstance(item["relationships"], list):
                    for rel in item["relationships"]:
                        _tgt_raw = str(rel.get("target_id") or "").strip()
                        tgt_id = resolve_target_id(_tgt_raw, self._id_map, self._latest_vbhn) or _tgt_raw
                        rel_type = str(rel.get("edge_type") or "").strip().upper().replace(" ", "_") or "UNMAPPED"
                        direction = rel.get("direction", "OUTGOING")
                        if tgt_id and tgt_id != doc_id:
                            src_id = tgt_id if direction == "INCOMING" else doc_id
                            dst_id = doc_id if direction == "INCOMING" else tgt_id
                            relations_buffer.append({
                                "source_id": src_id,
                                "target_id": dst_id,
                                "relation_type": rel_type,
                            })
                            self._rel_type_counter[rel_type] += 1
                else:
                    diagram = item.get("diagram_json") or item.get("diagram_data") or {}
                    if isinstance(diagram, dict):
                        for group_name in ["documentNamesByType", "documentNamesBySource"]:
                            group_data = diagram.get(group_name) or {}
                            is_incoming = (group_name == "documentNamesBySource")
                            if isinstance(group_data, dict):
                                for rel_k, doc_list in group_data.items():
                                    rel_type_clean = self._edge_ontology.get((group_name, str(rel_k))) or f"REL_{rel_k}"
                                    if isinstance(doc_list, list):
                                        for d_entry in doc_list:
                                            _tgt_raw = str(d_entry.get("id") or "").strip()
                                            tgt = resolve_target_id(_tgt_raw, self._id_map, self._latest_vbhn) or _tgt_raw
                                            if tgt and tgt != doc_id:
                                                relations_buffer.append({
                                                    "source_id": tgt if is_incoming else doc_id,
                                                    "target_id": doc_id if is_incoming else tgt,
                                                    "relation_type": rel_type_clean,
                                                })
                                                self._rel_type_counter[rel_type_clean] += 1

                # Bóc tách AST phân rã cây phân cấp
                if parse_chunks:
                    raw_text = item.get("full_text") or item.get("text") or item.get("html_raw") or ""
                    if len(raw_text) > 100:
                        try:
                            parsed = self.parser.parse_document(raw_text, metadata)
                            for c in parsed:
                                meta_c = c.get("metadata", {})
                                chunks_buffer.append({
                                    "chunk_id": str(c.get("chunk_id") or meta_c.get("chunk_id") or ""),
                                    "doc_id": doc_id,
                                    "article_id": str(c.get("article_id") or ""),
                                    "article_num": str(c.get("article_num") or ""),
                                    "hierarchy_path": str(c.get("hierarchy_path") or meta_c.get("hierarchy_path") or ""),
                                    "macro_label": str(c.get("macro_label") or meta_c.get("macro_label") or ""),
                                    "text": str(c.get("text") or c.get("content") or ""),
                                })
                        except Exception as parse_err:
                            logger.debug("Lỗi parse AST doc %s: %s", doc_id, parse_err)

                if len(docs_buffer) >= 500:
                    self.ingest_documents_batch(docs_buffer)
                    docs_buffer.clear()

                if len(relations_buffer) >= 1000:
                    self.ingest_legal_relations_batch(relations_buffer)
                    relations_buffer.clear()

                if len(chunks_buffer) >= 1000:
                    self.ingest_ast_hierarchy_batch(chunks_buffer)
                    chunks_buffer.clear()

        if docs_buffer:
            self.ingest_documents_batch(docs_buffer)
        if relations_buffer:
            self.ingest_legal_relations_batch(relations_buffer)
        if chunks_buffer:
            self.ingest_ast_hierarchy_batch(chunks_buffer)

        logger.info("✓ Hoàn tất nạp đồ thị Shard %s. Phân bố edge_type tích luỹ: %s",
                    file_path.name, self._rel_type_counter.most_common(25))
        if len(self._rel_type_counter) <= 1:
            logger.warning("CẢNH BÁO: đồ thị chỉ có %d loại quan hệ - kiểm tra lại ánh xạ ontology/nguồn shard!",
                           len(self._rel_type_counter))


def run_build_hin(
    metadata_path: str,
    uri: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    parse_chunks: bool = True,
    rebuild: bool = False,
) -> None:
    # rebuild=True: WIPE toàn bộ Neo4j + xóa checkpoint → dựng lại sạch bằng khóa canonical.
    client = Neo4jClient(uri=uri, user=user, password=password, drop_existing=rebuild)
    builder = HINGraphBuilder(neo4j_client=client)

    if rebuild:
        try:
            HIN_CHECKPOINT_FILE.unlink()
            logger.info("Đã xóa checkpoint HIN (%s) để dựng lại từ đầu.", HIN_CHECKPOINT_FILE.name)
        except FileNotFoundError:
            pass
    completed = load_hin_checkpoint()
    path = Path(metadata_path)

    if path.is_dir():
        files = sorted([
            f for f in path.glob("*.jsonl*")
            if not f.name.endswith(".quarantine.jsonl") and not f.name.endswith(".corrupted")
        ])
        logger.info("Tìm thấy %d shards (Đã nạp HIN trước đó: %d).", len(files), len(completed))
        # Lượt TOÀN CỤC: gộp map crawler_id->doc_number + map bản MỚI NHẤT của mỗi nhóm VBHN (liên-shard)
        global_id_map: Dict[str, str] = {}
        global_vbhn_acc: Dict[str, tuple] = {}
        for f in files:
            global_id_map.update(builder._scan_id_map(f, vbhn_acc=global_vbhn_acc))
        latest_vbhn = {slug: did for slug, (sign, did) in global_vbhn_acc.items()}
        logger.info("Khóa toàn cục (mọi shard): %d ánh xạ crawler_id->doc_number; %d nhóm VBHN lặp (resolve cạnh về bản mới nhất).",
                    len(global_id_map), len(latest_vbhn))
        for f in files:
            if f.name in completed:
                logger.info("[HIN SKIP] Bỏ qua Shard đã nạp: %s", f.name)
                continue
            builder.build_from_stream(f, parse_chunks=parse_chunks, id_map=global_id_map, latest_vbhn=latest_vbhn)
            completed.add(f.name)
            save_hin_checkpoint(completed)
    else:
        builder.build_from_stream(path, parse_chunks=parse_chunks)

    _dropped = getattr(client, "_dropped_total", 0)
    if _dropped:
        logger.error("⚠ CẢNH BÁO: %d bản ghi bị BỎ do lỗi nạp Neo4j — graph KHÔNG trọn vẹn (xem log).", _dropped)
    else:
        logger.info("✓ Không có bản ghi nào bị bỏ trong quá trình nạp.")
    client.close()
    logger.info("Quá trình xây dựng mạng HIN trên Neo4j đã hoàn tất mỹ mãn.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Xây dựng mạng thông tin dị thể HIN trên Neo4j")
    parser.add_argument("--metadata", default=str(config.STORAGE_ROOT / "raw_shards"))
    parser.add_argument("--uri", default=config.NEO4J_URI)
    parser.add_argument("--user", default=config.NEO4J_USER)
    parser.add_argument("--password", default=config.NEO4J_PASSWORD)
    parser.add_argument("--no-chunks", action="store_true", help="Chỉ nạp văn bản và quan hệ, bỏ qua nạp Chunk")
    parser.add_argument("--rebuild", action="store_true", help="WIPE Neo4j + xóa checkpoint rồi dựng lại sạch bằng khóa canonical")
    args = parser.parse_args()

    run_build_hin(
        metadata_path=args.metadata,
        uri=args.uri,
        user=args.user,
        password=args.password,
        parse_chunks=not args.no_chunks,
        rebuild=args.rebuild,
    )