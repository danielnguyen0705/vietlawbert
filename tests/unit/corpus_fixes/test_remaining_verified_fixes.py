"""
Kiểm thử đơn vị (100% dữ liệu tổng hợp) cho các lỗi định danh, phân cấp, kiểm toán và làm sạch.

Phạm vi kiểm chứng:
- `corpus_gate`: `QĐ-UBND` không bị gán `is_vbhn=True`; văn bản chứa `< 18 tuổi` không bị
  coi nhầm là HTML; `CONTAMINATED` không lọt vào hàng đợi OCR.
- `global_id`: tiêu đề chứa "hợp nhất doanh nghiệp" không bị xếp `Văn bản hợp nhất`;
  số hiệu địa phương dạng cũ `15-QD/UBND` bị gắn `is_collision_prone=True`.
- `ast_parser`: `"Phần Mở đầu"` và `"Chương Danh mục"` không bị cắt chữ đầu thành số La Mã;
  `chapter_id` trong Quy chế đính kèm mang `block_tag` tránh đụng độ với thân chính.
- `detectors`: dẫn chiếu nội bộ `"theo Điều 5"` trong Điều 10 không bị báo lệch phân cấp;
  bảng Markdown ống ngắn không bị báo nhầm là rác OCR.
- `text_cleaner` & `html_to_md`: `PHỤ LỤC` sau khối chữ ký được bảo toàn; `extract_doc_type`
  không bị `"Căn cứ Luật..."` đánh lừa; bảng HTML lồng nhau không gây `ValueError`.
"""

from __future__ import annotations

from bs4 import BeautifulSoup

from configs.global_id import classify_doc_number, doc_type_and_rank, is_collision_prone, normalize_doc_number
from preprocess.ast_parser import HybridASTParser
from preprocess.html_to_md import tables_to_markdown
from preprocess.text_cleaner import clean_boilerplate, extract_doc_type
from quality.corpus_audit.corpus_gate import evaluate_record_gate
from quality.corpus_audit.detectors import detect_hierarchy_anomaly, detect_ocr_corruption


def test_corpus_gate_separates_vbhn_and_handles_less_than_sign():
    local_rec = {
        "doc_id": "syn_loc_1",
        "doc_number": "17/2099/QĐ-UBND",
        "content_source": "detail_html",
        "html_status": "VALID",
        "full_text": "Điều 1. Người dưới < 18 tuổi được hưởng chế độ hỗ trợ giáo dục theo quy định của tỉnh.",
        "html_raw": "<div>broken ascii without accents only</div>",
    }
    ev = evaluate_record_gate(local_rec)
    assert ev["passed"] is True
    assert ev["is_vbhn"] is False  # địa phương không được đếm thành VBHN
    assert ev["vi_ratio"] is not None and ev["vi_ratio"] >= 0.15  # dùng full_text, không rơi về html_raw


def test_global_id_vbhn_title_and_old_provincial_collision():
    dt, _ = doc_type_and_rank("25/2099/NĐ-CP", "Nghị định về sáp nhập, hợp nhất doanh nghiệp nhà nước")
    assert dt == "Nghị định/Nghị quyết Chính phủ"
    assert is_collision_prone("15-QD/UBND") is True


def test_ast_parser_roman_boundary_and_attached_chapter_id():
    parser = HybridASTParser()
    text = (
        "Chương I. Quy định chung\n"
        "Điều 1. Phạm vi điều chỉnh của quyết định ban hành quy chế nội bộ.\n"
        "Phần Mở đầu nêu bối cảnh ban hành văn bản, không phải tiêu đề Phần M.\n"
        "Chương Danh mục hướng dẫn chỉ là câu dẫn giải thích thông thường.\n"
        "QUY CHẾ PHỐI HỢP GIẢ LẬP\n"
        "Chương I. Nguyên tắc phối hợp\n"
        "Điều 1. Nguyên tắc phối hợp giữa các đơn vị chuyên môn thuộc sở.\n"
    )
    chunks = parser.parse_document(text, {"doc_id": "SYN-DOC-1", "doc_number": "01/2099/SYN"})
    chapter_ids = {c["chapter_id"] for c in chunks if c.get("chapter_id")}
    # Không tạo ra Phần M hay Chương D giả từ "Phần Mở đầu" / "Chương Danh mục"
    assert all("Phần M" not in c["hierarchy_path"] for c in chunks)
    assert all("Chương D" not in c["hierarchy_path"] for c in chunks)
    # Chương I ở thân chính và Chương I ở Quy chế đính kèm phải có chapter_id khác nhau
    assert "SYN-DOC-1_ch_I" in chapter_ids
    assert any(cid.startswith("SYN-DOC-1_b") and cid.endswith("_ch_I") for cid in chapter_ids)


def test_detectors_inline_article_citation_and_compact_markdown_table():
    flag_cite, _ = detect_hierarchy_anomaly(
        "Chương II > Điều 10 > Khoản 1",
        "1. Mức xử phạt áp dụng theo quy định tại Điều 5 của văn bản này.",
    )
    assert flag_cite is False

    flag_mismatch, _ = detect_hierarchy_anomaly("Chương II > Điều 4", "Điều 5. Nội dung báo cáo định kỳ.")
    assert flag_mismatch is True

    compact_table = "|STT|Hạng mục|Tỷ lệ|\n|---|---|---|\n|1|Khảo sát thực địa|12,5%|\n|2|Tổng hợp dữ liệu|87,5%|"
    flag_ocr, _ = detect_ocr_corruption(compact_table)
    assert flag_ocr is False


def test_text_cleaner_preserves_appendix_and_extract_doc_type():
    raw = (
        "CHÍNH PHỦ\n"
        "NGHỊ ĐỊNH\n"
        "Căn cứ Luật Tổ chức Chính phủ ngày 19 tháng 6 năm 2015;\n"
        "Điều 1. Quy định chung về quản lý hồ sơ.\n"
        "TM. CHÍNH PHỦ\n"
        "THỦ TƯỚNG\n"
        "Nguyễn Văn Mẫu\n"
        "PHỤ LỤC I\n"
        "Danh mục biểu mẫu hồ sơ đính kèm nghị định này.\n"
    )
    assert extract_doc_type(raw) == "Nghị định"
    cleaned = clean_boilerplate(raw)
    assert "Nguyễn Văn Mẫu" not in cleaned
    assert "PHỤ LỤC I" in cleaned
    assert "Danh mục biểu mẫu hồ sơ" in cleaned


def test_html_to_md_nested_tables_no_crash():
    html = (
        "<div><table>"
        "<tr><th>Cột A</th><th>Cột B</th></tr>"
        "<tr><td>Dòng chính</td><td><table><tr><th>Con 1</th></tr><tr><td>Giá trị con</td></tr></table></td></tr>"
        "</table></div>"
    )
    soup = BeautifulSoup(html, "html.parser")
    tables_to_markdown(soup)
    out = soup.get_text("\n", strip=True)
    assert "Dòng chính" in out
    assert "Giá trị con" in out


def test_global_id_yearless_central_collision_and_dirty_docnum_cleanup():
    # 1) Số hiệu TW thiếu năm (581/QĐ-TTg, 25/NQ-CP) và địa phương có năm (89/2099/QĐ-UBND) đều phải collision-prone
    assert is_collision_prone("581/QĐ-TTg") is True
    assert is_collision_prone("25/NQ-CP") is True
    assert is_collision_prone("89/2099/QĐ-UBND") is True
    # 2) Số hiệu TW có năm 4 chữ số (hoặc QH15) giữ slug-only để không phá cạnh Neo4j/VLQA
    assert is_collision_prone("100/2019/NĐ-CP") is False
    assert is_collision_prone("03/2015/TT-BYT") is False
    assert is_collision_prone("70/2018/QH14") is False
    assert is_collision_prone("01/2004/TTLT-VKSNDTC-BCA-TANDTC-BTP-BQP-BTC") is False
    # 3) Thông tư liên tịch dài >40 ký tự phải VALID; dấu chấm mã cơ quan và rác cán bộ phải được làm sạch
    cls_ttlt, _ = classify_doc_number("01/2004/TTLT-VKSNDTC-BCA-TANDTC-BTP-BQP-BTC")
    assert cls_ttlt == "VALID"
    assert normalize_doc_number("18/2016/QĐ.UBND") == "18/2016/QD-UBND"
    assert normalize_doc_number("1126/2007/NQ-UBTVQH11 (1)") == "1126/2007/NQ-UBTVQH11"
    assert normalize_doc_number("581/QĐ-TTg (tạm nhập, chờ toàn văn)") == "581/QD-TTG"
    assert normalize_doc_number("1333/TP-KHTC Lỗi") == "1333/TP-KHTC"
    assert normalize_doc_number("96/2010/NĐ-CPvb tam thoi bi nhap nham do tim kiem ko thay") == "96/2010/ND-CP"


def test_ast_parser_rejoins_split_span_and_dotless_article():
    parser = HybridASTParser()
    text = (
        "Điều\n"
        "1.\n"
        "Phạm vi áp dụng của quy định giả lập về thủ tục hành chính.\n"
        "Điều 2 Phân loại hồ sơ\n"
        "Hồ sơ được phân loại theo nhóm mức độ ưu tiên xử lý trực tuyến.\n"
        "Điều 5 Luật này không được hiểu là tiêu đề điều mới trong cùng đoạn.\n"
    )
    chunks = parser.parse_document(text, {"doc_id": "SYN-SPAN-1", "doc_number": "02/2099/SYN"})
    art_nums = [c["article_num"] for c in chunks if c.get("article_num")]
    assert "1" in art_nums
    assert "2" in art_nums
    assert "5" not in art_nums


def test_ocr_quality_gate_and_pdf_picker():
    from pipeline.corpus_rescue import evaluate_ocr_quality_gate, pick_best_pdf_file

    # 1) pick_best_pdf_file bỏ template.pdf và ưu tiên bản gốc relatedType=1
    chosen = pick_best_pdf_file(
        [
            {"fileName": "template.pdf", "relatedType": 1},
            {"fileName": "phuluc.pdf", "relatedType": 2},
            {"fileName": "VanBanGoc_01.pdf", "relatedType": 1},
        ]
    )
    assert chosen and chosen["fileName"] == "VanBanGoc_01.pdf"

    # 2) Cổng 3 tầng OCR: accepted / needs_review / vision_residual
    good_text = "QUYẾT ĐỊNH Số 12/2099/QĐ-SYN. Điều 1. Phạm vi áp dụng cho toàn bộ quy trình kiểm thử tổng hợp. " * 4
    b1, r1 = evaluate_ocr_quality_gate(
        {"text": good_text, "vi_ratio": 0.28, "broken_ratio": 0.002, "needs_human_review": False},
        doc_number="12/2099/QĐ-SYN",
    )
    assert b1 == "accepted" and r1 == []

    b2, _ = evaluate_ocr_quality_gate(
        {"text": good_text, "vi_ratio": 0.24, "broken_ratio": 0.01, "needs_human_review": True},
        doc_number="12/2099/QĐ-SYN",
    )
    assert b2 == "needs_review"

    b3, r3 = evaluate_ocr_quality_gate(
        {"text": "DQc l$p - TE do Hanh phuc " * 20, "vi_ratio": 0.01, "broken_ratio": 0.25, "needs_human_review": True},
        doc_number="12/2099/QĐ-SYN",
    )
    assert b3 == "vision_residual" and len(r3) >= 2


def test_chinhphu_strict_identity_match_and_overlay_builder(tmp_path):
    import gzip
    import json
    from pipeline.corpus_rescue import (
        OVERLAY_FILENAME,
        merge_rescues_into_overlay,
        parse_chinhphu_search_rows,
        pick_verified_chinhphu_match,
    )
    from quality.corpus_audit.corpus_gate import evaluate_record_gate

    # 1) Chống khớp chuỗi con (14/2022 KHÔNG được ăn nhầm 114/2022)
    html = """
    <table>
      <tr>
        <td><a href="/?pageid=27160&docid=101">114/2022/NĐ-CP 30/12/2022</a></td>
        <td>30/12/2022</td>
        <td>Nghị định về thuế xuất nhập khẩu giả lập</td>
      </tr>
      <tr>
        <td><a href="/?pageid=27160&docid=102">14/2022/NĐ-CP 27/01/2022</a></td>
        <td>27/01/2022</td>
        <td>Nghị định sửa đổi quy định xử phạt vi phạm hành chính</td>
      </tr>
    </table>
    """
    rows = parse_chinhphu_search_rows(html)
    assert len(rows) == 2
    hit, mode = pick_verified_chinhphu_match(
        {"doc_number": "14/2022/NĐ-CP", "issued_date": "27/01/2022", "title": "Nghị định sửa đổi quy định xử phạt"},
        rows,
    )
    assert hit is not None and hit["href"].endswith("docid=102") and mode == "exact_unique"

    # 2) Số hiệu thiếu năm trùng nhiều năm: chỉ chọn đúng năm ban hành, từ chối nếu lệch năm
    yearless_cands = [
        {"href": "https://vanban.chinhphu.vn/?pageid=27160&docid=201", "doc_number": "581/QĐ-TTg", "issued_date": "06/05/2009", "title": "Chiến lược phát triển văn hóa"},
        {"href": "https://vanban.chinhphu.vn/?pageid=27160&docid=202", "doc_number": "581/QĐ-TTg", "issued_date": "12/05/2022", "title": "Ban Chỉ đạo phòng chống rửa tiền"},
    ]
    hit2, _ = pick_verified_chinhphu_match(
        {"doc_number": "581/QĐ-TTg", "issued_date": "12/05/2022", "title": "Thành lập Ban Chỉ đạo phòng chống rửa tiền"},
        yearless_cands,
    )
    assert hit2 is not None and hit2["href"].endswith("docid=202")
    miss, miss_reason = pick_verified_chinhphu_match(
        {"doc_number": "581/QĐ-TTg", "issued_date": "03/07/2024", "title": "Miễn nhiệm chức vụ Phó Chủ tịch"},
        yearless_cands,
    )
    assert miss is None and miss_reason == "ambiguous_year_or_title"

    # 3) build_rescue_shard: ghép metadata gốc + thay full_text sạch, phải ĐẠT evaluate_record_gate
    shards_dir = tmp_path / "raw_shards"
    shards_dir.mkdir()
    base_rec = {
        "item_id": "999001",
        "doc_id": "999001",
        "doc_number": "14/2022/NĐ-CP",
        "title": "Nghị định giả lập",
        "html_status": "EMPTY",
        "html_raw": "",
        "full_text": "",
        "content_source": None,
        "relationships": [{"target_id": "123", "target_name": "Luật mẫu"}],
    }
    with gzip.open(shards_dir / "crawl_pages_00001_00010.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps(base_rec, ensure_ascii=False) + "\n")

    clean_text = "NGHỊ ĐỊNH Số 14/2022/NĐ-CP. Điều 1. Phạm vi điều chỉnh của văn bản pháp luật kiểm thử tổng hợp về xử phạt hành chính. " * 4
    rescue_map = {
        "999001": {
            "doc_id": "999001",
            "doc_number": "14/2022/NĐ-CP",
            "source_portal": "vanban.chinhphu.vn",
            "pdf_path": "/tmp/999001.pdf",
            "vi_ratio_after": 0.29,
            "broken_ratio_after": 0.001,
            "method": "ocr",
            "gate_bucket": "accepted",
            "full_text": clean_text,
        }
    }
    out_overlay = shards_dir / OVERLAY_FILENAME
    res = merge_rescues_into_overlay(shards_dir=shards_dir, rescue_map=rescue_map, out_path=out_overlay)
    assert res["written_passed_gate"] == 1
    with gzip.open(out_overlay, "rt", encoding="utf-8") as f:
        written = json.loads(f.readline())
    assert written["relationships"] == base_rec["relationships"]
    assert written["rescued_from"] == "vanban.chinhphu.vn"
    assert evaluate_record_gate(written)["passed"] is True
