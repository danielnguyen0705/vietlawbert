"""
Bộ phân tích cú pháp phân cấp pháp lý lai (Hybrid Legal AST Parser) cho văn bản Việt Nam.

Vai trò trong kiến trúc:
- Phân rã văn bản quy phạm pháp luật thành các phân đoạn (chunk) giàu ngữ cảnh theo
  cây phân cấp: `Phần -> Chương -> Mục -> Tiểu mục -> Điều (kể cả Điều 15a, 28b) -> Khoản`,
  đồng thời hỗ trợ tách khối văn bản đính kèm (`Quy chế`, `Quy định` ban hành kèm theo).
- Gắn mã định danh nhất quán (`chunk_id`, `article_id`, `chapter_id`, `hierarchy_path`)
  làm khóa chung giữa Qdrant, Elasticsearch và đồ thị Neo4j HIN.
"""

from __future__ import annotations

import re
import unicodedata
import logging
from configs.logging_config import get_subsystem_logger
from typing import Dict, Any, List, Optional, Tuple

logger = get_subsystem_logger("preprocess", "ast_parser")


class LegalHierarchyTracker:
    """Theo dõi trạng thái phân cấp văn cảnh với cơ chế xóa rò rỉ tầng thấp."""
    def __init__(self):
        self.current_part: str = ""
        self.current_chapter: str = ""
        self.current_chapter_id: str = ""   # P3: định danh chương first-class (doc/chương/điều/khoản)
        self.current_section: str = ""
        self.current_subsection: str = ""
        self.current_article: str = ""
        self.current_article_title: str = ""
        self.block_tag: str = ""   # namespace khối phụ lục (Quy chế/Quy định ban hành kèm) chống va chạm số Điều

    def reset_part(self, part_name: str):
        self.current_part = part_name
        self.current_chapter = ""
        self.current_chapter_id = ""
        self.current_section = ""
        self.current_subsection = ""
        self.current_article = ""
        self.current_article_title = ""

    def reset_chapter(self, chapter_name: str, chapter_id: str = ""):
        self.current_chapter = chapter_name
        self.current_chapter_id = chapter_id
        self.current_section = ""
        self.current_subsection = ""
        self.current_article = ""
        self.current_article_title = ""

    def reset_section(self, section_name: str):
        self.current_section = section_name
        self.current_subsection = ""
        self.current_article = ""
        self.current_article_title = ""

    def reset_subsection(self, subsection_name: str):
        self.current_subsection = subsection_name
        self.current_article = ""
        self.current_article_title = ""

    def get_hierarchy_path(self, clause: Optional[str] = None, point: Optional[str] = None) -> str:
        nodes = []
        if self.current_part:
            nodes.append(self.current_part)
        if self.current_chapter:
            nodes.append(self.current_chapter)
        if self.current_section:
            nodes.append(self.current_section)
        if self.current_subsection:
            nodes.append(self.current_subsection)
        if self.current_article:
            art_str = f"Điều {self.current_article}"
            if self.current_article_title:
                art_str += f" ({self.current_article_title})"
            nodes.append(art_str)
        if clause:
            nodes.append(f"Khoản {clause}")
        if point:
            nodes.append(f"Điểm {point}")
        return " > ".join(nodes) if nodes else "Toàn văn"

    def get_macro_label(self) -> str:
        # macro_label là NHÃN PHÂN NHÓM dạng KEYWORD (hard-negative mining gom theo chương/phần,
        # Qdrant payload, index RANGE Neo4j). Với văn bản bị mất ký tự xuống dòng (HTML phẳng 1 dòng),
        # regex ^Chương...(.*)$ có thể nuốt cả thân văn bản vào nhãn → vượt giới hạn index ~32KB
        # khiến RỚT NGUYÊN lô 1000 bản ghi. Cắt về 200 ký tự: an toàn index, giữ nguyên ngữ nghĩa gom nhóm.
        lbl = self.current_chapter or self.current_part or "CHUNG"
        return lbl[:200] if len(lbl) > 200 else lbl


class HybridASTParser:
    def __init__(self):
        # Nhận cả 'Phần I', 'Phần 1' LẪN 'Phần thứ nhất/hai/...'; buộc lookahead dấu ngăn sau số La Mã
        # để tránh 'Phần Mở đầu' bắt chữ 'M', 'Chương Danh mục' bắt chữ 'D', 'Chương Việc...' bắt 'V'.
        self.re_part = re.compile(r'^(?:PHẦN|Phần)\s+(thứ\s+[^\s:.]+|[IVXLCDM\d]+)(?=[\s.:]|$)[\.:\s]*(.*)$', re.MULTILINE)
        self.re_chapter = re.compile(r'^(?:CHƯƠNG|Chương)\s+([IVXLCDM\d]+)(?=[\s.:]|$)[\.:\s]*(.*)$', re.MULTILINE)
        self.re_section = re.compile(r'^(?:MỤC|Mục)\s+(\d+)(?=[\s.:]|$)[\.:\s]*(.*)$', re.MULTILINE)
        # Tiểu mục: cấp giữa Mục và Điều (Bộ luật Dân sự/Hình sự dùng). 'Tiểu mục' không khớp '^Mục'
        # nên không đụng re_section; vẫn kiểm tra trước re_section trong vòng lặp cho rõ ý.
        self.re_subsection = re.compile(r'^(?:TIỂU MỤC|Tiểu mục)\s+(\d+)(?=[\s.:]|$)[\.:\s]*(.*)$', re.MULTILINE)
        # Hỗ trợ cả số nguyên lẫn số kèm chữ cái (Điều 15a, Điều 28b), kể cả dạng không dấu chấm
        # 'Điều 6 Phân loại rủi ro' (bắt buộc chữ cái HOA mở đầu tiêu đề, loại trừ câu dẫn 'Điều 5 Luật...').
        _UPPER_VI = "A-ZÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ"
        self.re_article = re.compile(
            rf'^(?:ĐIỀU|Điều)\s+(\d+[a-zA-ZđĐ]?)'
            rf'(?:(?:[.:]\s*|\s+(?!(?:Luật|Bộ\s+luật|Nghị\s+định|Thông\s+tư|Quyết\s+định|Nghị\s+quyết|Pháp\s+lệnh)\b)(?=[{_UPPER_VI}]))(.*)|\s*$)',
            re.MULTILINE,
        )
        # Dòng ĐỊNH NGHĨA footnote của VBHN hợp nhất ("3 Khoản này được sửa đổi…") → bộ số footnote.
        self.re_footnote_def = re.compile(
            r'^\s*(\d{1,3})\s+(?:Điều|Khoản|Điểm|Cụm từ|Chương|Mục|Tên|Phụ lục).{0,60}?'
            r'(?:được\s+(?:sửa đổi|bổ sung|bãi bỏ|thay thế|hủy bỏ|huỷ bỏ|ban hành)|bị\s+(?:bãi bỏ|thay thế|hủy bỏ))',
            re.IGNORECASE)
        self.re_clause = re.compile(r'^(?:[*_]{0,2})(\d+)[\.\)\/][\s\xa0]+(.*)$')
        self.re_point = re.compile(r'^(?:[*_]{0,2})([a-zđ])[\.\)\/][\s\xa0]+(.*)$', re.IGNORECASE)
        # Khối phụ lục đính kèm (Quyết định 'ban hành kèm theo' QUY CHẾ/QUY ĐỊNH…) — có hệ Điều RIÊNG.
        # Negative lookahead: KHÔNG bắt 'QUY ĐỊNH CHUNG/CỤ THỂ/CHI TIẾT/CHUNG...' vì đó là TIÊU ĐỀ
        # CHƯƠNG trong chính văn bản, không phải văn bản đính kèm → tránh gán nhãn hierarchy tùy hứng.
        self.re_attached = re.compile(
            r'^(QUY CHẾ|QUY ĐỊNH|ĐIỀU LỆ|NỘI QUY|QUY TRÌNH|QUY CHUẨN)\b'
            r'(?!\s+(?:CHUNG|CỤ\s+THỂ|CHI\s+TIẾT|CHUYÊN))')

    # Ranh giới cấu trúc để khôi phục văn bản bị mất ký tự xuống dòng (HTML phẳng 1 dòng).
    _RE_FLAT_BOUNDARY = re.compile(
        r"(?=(?:Tiểu\s+[Mm]ục\s+\d|"
        r"(?<![Tt]iểu )(?:ĐIỀU|Điều|CHƯƠNG|Chương|MỤC|Mục|PHẦN|Phần)\s+(?:thứ\s+|[IVXLCDM\d])))"
    )
    # P5: prefix rác 'Document Content' do crawler chèn ở ĐẦU văn bản (~19% bản ghi VALID).
    _RE_DOC_PREFIX = re.compile(r"\A\s*Document Content\s*\n?")
    # Khôi phục tiêu đề bị tách xuống dòng do thẻ <span> rời của HTML VBPL 2025-2026 (vd 'Điều\n1.' -> 'Điều 1.').
    _RE_SPLIT_HEADING_SPAN = re.compile(
        r"(?m)^\s*((?:ĐIỀU|Điều|CHƯƠNG|Chương|MỤC|Mục|PHẦN|Phần|TIỂU\s*MỤC|Tiểu\s*mục))\s*\n+\s*"
        r"((?:thứ\s+[^\s:.]+|\d+[a-zA-ZđĐ]?|[IVXLCDM]+)(?:[.:]|\s|$))"
    )

    def _normalize_text(self, text: str) -> str:
        """P5: chuẩn hóa tối thiểu trước khi parse — NFKC gộp NBSP(\\xa0)→space, cắt prefix
        'Document Content', ghép lại nhãn 'Điều\\n1.' bị tách span, gộp space ngang và giữ '\\n'."""
        text = unicodedata.normalize("NFKC", text)
        text = self._RE_DOC_PREFIX.sub("", text)
        text = self._RE_SPLIT_HEADING_SPAN.sub(r"\1 \2", text)
        text = re.sub(r"[^\S\n]{2,}", " ", text)
        return text

    def _resplit_if_flat(self, text: str) -> str:
        """Nếu văn bản bị dồn thành 1-2 dòng khổng lồ (crawler trả HTML phẳng), chèn lại
        ký tự xuống dòng TRƯỚC mỗi mốc Phần/Chương/Mục/Điều để parser dòng-cơ-sở hoạt động.
        Chỉ kích hoạt khi phát hiện dồn dòng (tránh đụng văn bản bình thường)."""
        lines = [l for l in text.splitlines() if l.strip()]
        if not lines:
            return text
        longest = max(len(l) for l in lines)
        flat = (longest > 3000) or (len(lines) <= 2 and len(text) > 1500)
        if not flat:
            return text
        return self._RE_FLAT_BOUNDARY.sub("\n", text)

    def _resolve_art_num(self, raw: str, prev, fset):
        """Khôi phục số Điều bị dán footnote hợp nhất (Hiến pháp: 91->9, 1104->110).
        CHỈ sửa khi: văn bản có dòng định nghĩa footnote (fset khác rỗng), đuôi bị bỏ nằm trong
        fset, và phần còn lại == prev+1 (nối đúng dãy Điều). Bảo thủ: chỉ rút ngắn, không nới số
        -> luật sửa đổi (fset rỗng, trích số Điều đích lộn xộn) KHÔNG bị đụng."""
        is_num = raw.isdigit()
        if prev is None:
            return raw, (int(raw) if is_num else None)
        if not is_num:
            return raw, prev
        n = int(raw); exp = prev + 1
        if n != exp and fset:
            for k in (1, 2):
                if len(raw) > k and raw[-k:] in fset and raw[:-k].isdigit() and int(raw[:-k]) == exp:
                    return raw[:-k], exp
        return raw, n

    def parse_document(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not text or not text.strip():
            return []

        text = self._normalize_text(text)
        text = self._resplit_if_flat(text)

        doc_id = str(metadata.get("doc_id") or metadata.get("item_id") or "UNKNOWN_DOC")
        doc_number = str(metadata.get("doc_number") or metadata.get("docNum") or "N/A")
        doc_title = str(metadata.get("title") or metadata.get("source_doc") or "Văn bản pháp luật")
        eff_date = str(metadata.get("effective_date") or metadata.get("effFrom") or "Chưa xác định")
        status = str(metadata.get("status") or "Còn hiệu lực")
        org = str(metadata.get("co_quan") or metadata.get("org") or "N/A")

        meta_header = (
            f"[META] Văn bản: {doc_number} | Tiêu đề: {doc_title} | "
            f"Cơ quan: {org} | Hiệu lực: {eff_date} | Tình trạng: {status}\n"
        )

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        footnote_set = {m.group(1) for m in (self.re_footnote_def.match(l) for l in lines) if m}
        tracker = LegalHierarchyTracker()
        chunks: List[Dict[str, Any]] = []

        current_article_lines: List[str] = []
        current_art_num: Optional[str] = None
        block_counter = 0
        seen_article = False
        prev_art = None   # số Điều liền trước (để khôi phục số bị dán footnote)

        def flush_article_buffer():
            nonlocal current_article_lines, current_art_num
            if not current_art_num or not current_article_lines:
                current_article_lines = []
                return

            art_body = "\n".join(current_article_lines)
            sub_chunks = self._break_down_article(art_body, current_art_num, tracker, meta_header, metadata, doc_id)
            chunks.extend(sub_chunks)
            current_article_lines = []

        for line in lines:
            # Phụ lục đính kèm (chỉ nhận SAU khi đã thấy Điều đầu — để không nhầm tiêu đề 'QUY ĐỊNH CHUNG')
            if seen_article and self.re_attached.match(line):
                flush_article_buffer()
                current_art_num = None            # reset: không phát lại số Điều cũ của thân dưới namespace
                prev_art = None                   # phụ lục đính kèm = hệ Điều riêng -> reset dãy khôi phục
                block_counter += 1
                tracker.reset_part("")
                tracker.block_tag = f"b{block_counter}"
                tracker.current_chapter = line.strip()[:120]
                continue

            m_part = self.re_part.match(line)
            if m_part:
                flush_article_buffer()
                current_art_num = None   # ranh giới Phần ĐÓNG điều trước: không gán dòng sau vào số Điều cũ
                tracker.reset_part(f"Phần {m_part.group(1)}")
                continue

            m_chap = self.re_chapter.match(line)
            if m_chap:
                flush_article_buffer()
                current_art_num = None   # ranh giới Chương ĐÓNG điều trước (sửa lỗi 'art_4 nhưng nội dung Điều 5')
                chap_title = m_chap.group(2).strip()
                _blk_ch = f"_{tracker.block_tag}" if getattr(tracker, "block_tag", "") else ""
                tracker.reset_chapter(
                    f"Chương {m_chap.group(1)}" + (f" - {chap_title}" if chap_title else ""),
                    chapter_id=f"{doc_id}{_blk_ch}_ch_{m_chap.group(1)}",
                )
                continue

            m_subsec = self.re_subsection.match(line)
            if m_subsec:
                flush_article_buffer()
                current_art_num = None   # ranh giới Tiểu mục ĐÓNG điều trước
                subsec_title = m_subsec.group(2).strip()
                tracker.reset_subsection(f"Tiểu mục {m_subsec.group(1)}" + (f" - {subsec_title}" if subsec_title else ""))
                continue

            m_sec = self.re_section.match(line)
            if m_sec:
                flush_article_buffer()
                current_art_num = None   # ranh giới Mục ĐÓNG điều trước
                sec_title = m_sec.group(2).strip()
                tracker.reset_section(f"Mục {m_sec.group(1)}" + (f" - {sec_title}" if sec_title else ""))
                continue

            m_art = self.re_article.match(line)
            if m_art:
                flush_article_buffer()
                current_art_num, prev_art = self._resolve_art_num(m_art.group(1), prev_art, footnote_set)
                seen_article = True
                tracker.current_article = current_art_num
                tracker.current_article_title = (m_art.group(2) or "").strip()
                current_article_lines.append(line)
                continue

            if current_art_num:
                current_article_lines.append(line)
            elif len(line) > 40:
                if not seen_article:
                    # Tiền văn THẬT (trước Điều đầu tiên) = căn cứ ban hành.
                    raw_text_chunk = f"{meta_header}[HIERARCHY] Căn cứ pháp lý\n[CONTENT] {line}"
                    chunks.append({
                        "chunk_id": f"{doc_id}_preamble_{len(chunks)}",
                        "doc_id": doc_id,
                        "doc_number": doc_number,
                        "article_id": "",
                        "article_num": "",
                        "chapter_id": "",
                        "clause_id": "",
                        "macro_label": "CAN_CU",
                        "hierarchy_path": "Lời mở đầu / Căn cứ ban hành",
                        "text": raw_text_chunk,
                        "content": raw_text_chunk,
                        "metadata": metadata,
                    })
                else:
                    # Dòng mồ côi SAU tiêu đề chương/mục (không còn Điều hiện hành) — KHÔNG phải căn cứ.
                    # Gắn đúng ngữ cảnh chương hiện tại thay vì dán nhãn 'Căn cứ pháp lý' tùy hứng.
                    h_path = tracker.get_hierarchy_path()
                    raw_text_chunk = f"{meta_header}[HIERARCHY] {h_path}\n[CONTENT] {line}"
                    chunks.append({
                        "chunk_id": f"{doc_id}_section_{len(chunks)}",
                        "doc_id": doc_id,
                        "doc_number": doc_number,
                        "article_id": "",
                        "article_num": "",
                        "chapter_id": tracker.current_chapter_id,
                        "clause_id": "",
                        "macro_label": tracker.get_macro_label(),
                        "hierarchy_path": h_path,
                        "text": raw_text_chunk,
                        "content": raw_text_chunk,
                        "metadata": metadata,
                    })

        flush_article_buffer()
        return chunks

    def _break_down_article(
        self,
        art_body: str,
        art_num: str,
        tracker: LegalHierarchyTracker,
        meta_header: str,
        metadata: Dict[str, Any],
        doc_id: str,
    ) -> List[Dict[str, Any]]:
        sub_chunks: List[Dict[str, Any]] = []
        lines = art_body.splitlines()
        lead_content = lines[0] if lines else f"Điều {art_num}"

        clauses: List[Tuple[Optional[str], List[str]]] = []
        current_clause_num: Optional[str] = None
        current_clause_lines: List[str] = []

        for line in lines[1:]:
            m_cl = self.re_clause.match(line)
            if m_cl:
                if current_clause_lines or current_clause_num:
                    clauses.append((current_clause_num, current_clause_lines))
                current_clause_num = m_cl.group(1)
                current_clause_lines = [line]
            else:
                if current_clause_num:
                    current_clause_lines.append(line)
                else:
                    lead_content += "\n" + line

        if current_clause_lines or current_clause_num:
            clauses.append((current_clause_num, current_clause_lines))

        macro_label = tracker.get_macro_label()
        _blk = f"_{tracker.block_tag}" if getattr(tracker, "block_tag", "") else ""
        canonical_art_id = f"{doc_id}{_blk}_art_{art_num}"
        doc_number = metadata.get("doc_number", "N/A")

        if not clauses:
            # Chốt chặn node CỤT: nếu bỏ nhãn 'Điều N.' mà phần thực < 10 ký tự (vd chỉ 'Điều 1.'),
            # KHÔNG phát node rỗng (tránh chunk vô nghĩa làm nhiễu embedding & rớt gate Tier-1).
            body_only = re.sub(
                r"^\s*Điều\s+\d+[a-zA-ZđĐ]?\s*[\.:]?\s*",
                "",
                art_body.strip(),
                flags=re.IGNORECASE,
            ).strip()
            if len(body_only) < 10:
                logger.debug("Bỏ node điều rỗng (chỉ nhãn/tiêu đề): %s Điều %s", doc_id, art_num)
                return sub_chunks   # [] — không phát
            h_path = tracker.get_hierarchy_path()
            raw_text_chunk = f"{meta_header}[HIERARCHY] {h_path}\n[CONTENT] {art_body.strip()}"
            sub_chunks.append({
                "chunk_id": canonical_art_id,
                "doc_id": doc_id,
                "doc_number": doc_number,
                "article_id": canonical_art_id,
                "article_num": str(art_num),
                "chapter_id": tracker.current_chapter_id,
                "clause_id": "",
                "macro_label": macro_label,
                "hierarchy_path": h_path,
                "text": raw_text_chunk,
                "content": raw_text_chunk,
                "metadata": metadata,
            })
            return sub_chunks

        if len(lead_content.strip()) > 30:
            h_path = tracker.get_hierarchy_path()
            raw_text_chunk = f"{meta_header}[HIERARCHY] {h_path}\n[CONTENT] {lead_content.strip()}"
            sub_chunks.append({
                "chunk_id": f"{canonical_art_id}_root",
                "doc_id": doc_id,
                "doc_number": doc_number,
                "article_id": canonical_art_id,
                "article_num": str(art_num),
                "chapter_id": tracker.current_chapter_id,
                "clause_id": "",
                "macro_label": macro_label,
                "hierarchy_path": h_path,
                "text": raw_text_chunk,
                "content": raw_text_chunk,
                "metadata": metadata,
            })

        for cl_num, cl_lines in clauses:
            cl_text = "\n".join(cl_lines).strip()
            h_path = tracker.get_hierarchy_path(clause=cl_num)
            raw_text_chunk = f"{meta_header}[HIERARCHY] {h_path}\n[CONTENT] {cl_text}"
            sub_chunks.append({
                "chunk_id": f"{canonical_art_id}_cl_{cl_num}",
                "doc_id": doc_id,
                "doc_number": doc_number,
                "article_id": canonical_art_id,
                "article_num": str(art_num),
                "chapter_id": tracker.current_chapter_id,
                "clause_id": f"{canonical_art_id}_cl_{cl_num}",
                "macro_label": macro_label,
                "hierarchy_path": h_path,
                "text": raw_text_chunk,
                "content": raw_text_chunk,
                "metadata": metadata,
            })

        return sub_chunks