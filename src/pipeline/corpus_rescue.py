"""
Phân hệ cứu hộ ngữ liệu & kiểm định chất lượng OCR thống nhất cho VietLawBERT.

Vai trò trong kiến trúc hệ thống:
- Hợp nhất toàn bộ quy trình khôi phục văn bản lỗi/rỗng trước pha nạp dữ liệu (`ingest_pipeline`)
  và dựng đồ thị (`build_hin_graph`) vào một mô-đun duy nhất, không chỉnh sửa 161 shard thô gốc:
  1. **Cứu PDF lỗi trên VBPL (`run_vbpl_pdf_rescue`):** tự dò động mã Next.js Server Action
     `getDownloadFiles` trên `vbpl.vn`, tải PDF gốc công lập qua MinIO gateway của Bộ Tư pháp
     (`vbpl-bientap-gateway.moj.gov.vn`), cắt byte rác trước header `%PDF-`, rồi chạy OCR song song
     (`PyMuPDF 300 DPI + Tesseract vie`, khóa `OMP_THREAD_LIMIT=1`).
  2. **Tải bù văn bản thật sự rỗng từ Cổng TTĐT Chính phủ (`run_chinhphu_empty_rescue`):**
     gọi thuần HTTP (ASP.NET WebForms `POST`) vào `vanban.chinhphu.vn`, áp dụng xác minh danh tính
     2 lớp (`số hiệu chuẩn hóa` + `năm ban hành / tiêu đề đã bỏ tiền tố`) chống bắt nhầm văn bản
     thiếu năm khác năm (như `581/QĐ-TTg`), tải PDF ký số đối chứng và OCR song song.
  3. **Bóc bù toàn văn HTML / DOCX sạch (`run_chinhphu_html_salvage`):** vớt nhóm văn bản
     `no_pdf_on_detail` trên `vanban.chinhphu.vn` có sẵn toàn văn HTML hoặc `.docx` (không cần OCR).
  4. **Cổng kiểm định chất lượng OCR 3 tầng (`evaluate_ocr_quality_gate`):**
     - Cổng 1 (ngôn ngữ & ký tự vỡ): `chars >= 200`, `vi_ratio >= 0.15`, `broken_ratio <= 0.08`.
     - Cổng 2 (cấu trúc & danh tính): có dấu hiệu cấu trúc pháp lý hoặc khớp chữ số số hiệu.
     - Cổng 3 (phân rổ minh bạch): `accepted` / `needs_review` / `vision_residual`.
  5. **Dựng shard bổ sung không xâm phạm (`merge_rescues_into_overlay`):** kế thừa trọn vẹn metadata
     gốc (`metadata_api`, `metadata_detail`, `diagram_json`, `relationships`), chỉ thay toàn văn
     bằng bản cứu `accepted`, kiểm định lại qua `evaluate_record_gate` rồi xuất duy nhất một tệp
     `data/raw_shards/crawl_pages_99999_rescued_overlay.jsonl.gz`.

Mọi tệp PDF gốc/ký số đều được giữ tại `RAW_PDFS_DIR/{doc_id}.pdf` để phục vụ đồng thời OCR tái lập
và hiển thị bản đối chứng nguồn trong giao diện Demo Gradio.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import gzip
import io
import json
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import quote, urljoin

import httpx
from bs4 import BeautifulSoup

from configs.global_id import normalize_doc_number
from configs.logging_config import get_subsystem_logger
from configs.paths import RAW_PDFS_DIR, RAW_SHARDS_DIR, REPORTS_DIR
from preprocess.html_to_md import tables_to_markdown
from preprocess.pdf_restore import restore_pdf
from preprocess.text_cleaner import clean_boilerplate, normalize_unicode
from quality.corpus_audit.corpus_gate import compute_vi_ratio, evaluate_record_gate
from quality.crawl_audit import safe_read_jsonl

logger = get_subsystem_logger("pipeline", "corpus_rescue")

OVERLAY_FILENAME = "crawl_pages_99999_rescued_overlay.jsonl.gz"

_VBPL_PROBE_URL = "https://vbpl.vn/van-ban/chi-tiet/quyet-dinh--187312?tabs=tai-ve"
_VBPL_MINIO_BASE = "https://vbpl-bientap-gateway.moj.gov.vn/api/qtdc/public/doc/minio/buckets/vbpl"
_FALLBACK_GET_FILES_ACTION = "6060648863201a6ffd98303495e329d4db0d549d8e"

_CHINHPHU_BASE_URL = "https://vanban.chinhphu.vn"
_CHINHPHU_SEARCH_URL = "https://vanban.chinhphu.vn/he-thong-van-ban"

_DEFAULT_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

_LEGAL_MARKER_RE = re.compile(
    r"\b(?:điều\s+\d+|chương\s+[ivxlcdm\d]+|khoản\s+\d+|quyết\s+định|nghị\s+định|"
    r"thông\s+tư|nghị\s+quyết|ủy\s+ban\s+nhân\s+dân|chính\s+phủ|bộ\s+trưởng|căn\s+cứ)\b",
    re.IGNORECASE,
)
_RE_YEAR = re.compile(r"(19|20)\d{2}")
_RE_DATE_DMY = re.compile(r"\b(\d{1,2}/\d{1,2}/(?:19|20)\d{2})\b")
_RE_TOKEN = re.compile(
    r"[0-9a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]+",
    re.IGNORECASE,
)
_RE_TITLE_NOISE = re.compile(
    r"^(?:văn\s+bản\s+hợp\s+nhất|quyết\s+định|nghị\s+định|thông\s+tư(?:\s+liên\s+tịch)?|"
    r"nghị\s+quyết|luật|pháp\s+lệnh|chỉ\s+thị|lệnh)\s+số\s+\S+\s*",
    re.IGNORECASE,
)


# =============================================================================
# 1. CỔNG KIỂM ĐỊNH CHẤT LƯỢNG OCR 3 TẦNG
# =============================================================================

def evaluate_ocr_quality_gate(
    restore_res: Dict[str, Any],
    doc_number: str = "",
    min_vi_ratio: float = 0.15,
    max_broken_ratio: float = 0.08,
    min_chars: int = 200,
) -> Tuple[str, List[str]]:
    """Đánh giá đầu ra OCR/khôi phục qua 3 tầng kiểm định chống rác và lạc nội dung.

    Trả về `(bucket, reasons)` gồm `accepted`, `needs_review`, hoặc `vision_residual`.
    """
    reasons: List[str] = []
    text = str(restore_res.get("text") or "").strip()
    vi_ratio = float(restore_res.get("vi_ratio") or 0.0)
    broken = float(restore_res.get("broken_ratio") or 0.0)
    chars = len(text)
    needs_review = bool(restore_res.get("needs_human_review", False))

    if chars < min_chars:
        reasons.append(f"short_text:{chars}<{min_chars}")
    if vi_ratio < min_vi_ratio:
        reasons.append(f"low_vi:{vi_ratio:.4f}<{min_vi_ratio}")
    if broken > max_broken_ratio:
        reasons.append(f"high_broken:{broken:.4f}>{max_broken_ratio}")

    has_legal_marker = bool(_LEGAL_MARKER_RE.search(text))
    num_match = re.search(r"\d+", doc_number or "")
    has_doc_digits = bool(num_match and num_match.group(0) in text[:1500])
    if not has_legal_marker and not has_doc_digits:
        reasons.append("no_legal_structure_or_docnum")

    if reasons:
        return "vision_residual", reasons
    if needs_review:
        return "needs_review", ["ocr_clean_flagged_suspicious_tokens"]
    return "accepted", []


# =============================================================================
# 2. CỨU HỘ PDF TỪ CỔNG CÔNG LẬP VBPL (BỘ TƯ PHÁP)
# =============================================================================

def _decode_next_action_files(text: str) -> List[Dict[str, Any]]:
    """Giải mã phản hồi Next.js Server Action `text/x-component` lấy danh sách tệp đính kèm."""
    for line in (text or "").splitlines():
        if ":" not in line:
            continue
        _, payload = line.split(":", 1)
        payload = payload.strip()
        if not payload or payload[0] not in ("[", "{"):
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list) and all(isinstance(x, dict) for x in obj):
            return obj
        if isinstance(obj, dict):
            for key in ("data", "files", "items"):
                val = obj.get(key)
                if isinstance(val, list):
                    return val
    return []


def pick_best_pdf_file(files: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Chọn tệp PDF toàn văn ưu tiên nhất (bỏ `template.pdf`, ưu tiên bản gốc `relatedType=1`)."""
    candidates = []
    for f in files or []:
        if not isinstance(f, dict):
            continue
        fname = str(f.get("fileName") or "").strip()
        url = str(f.get("presignedUrl") or "").strip()
        low = fname.lower()
        if (not fname and not url) or "template.pdf" in low:
            continue
        if low.endswith(".pdf") or ".pdf" in url.lower():
            rel = int(f.get("relatedType") or 99)
            prio = 0 if (rel == 1 or "vanbangoc" in low or "toanvan" in low) else 1
            candidates.append((prio, rel, int(f.get("fileOrder") or 0), f))
    if not candidates:
        return None
    candidates.sort(key=lambda t: (t[0], t[1], t[2]))
    return candidates[0][3]


async def _discover_get_files_action(client: httpx.AsyncClient) -> str:
    """Tự động dò mã Next.js Server Action `getDownloadFiles` từ chunk JS công khai của `vbpl.vn`."""
    try:
        r = await client.get(_VBPL_PROBE_URL)
        if r.status_code == 200:
            chunks = sorted(set(re.findall(r"/_next/static/chunks/[^\"']+\.js", r.text)))
            for chunk in chunks:
                if "app/" in chunk or "webpack" in chunk or "framework" in chunk:
                    continue
                js_resp = await client.get(f"https://vbpl.vn{chunk}")
                if js_resp.status_code != 200 or "getDownloadFiles" not in js_resp.text:
                    continue
                m = re.search(
                    r'createServerReference\)\("([0-9a-f]{32,64})"[^)]*?"getDownloadFiles"\)',
                    js_resp.text,
                )
                if m:
                    logger.info("Đã dò động mã Server Action getDownloadFiles=%s", m.group(1))
                    return m.group(1)
    except Exception as exc:
        logger.warning("Không dò động được getDownloadFiles (%s), dùng mã dự phòng.", exc)
    return _FALLBACK_GET_FILES_ACTION


def _ocr_single_pdf_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Chạy OCR một tệp PDF trong tiến trình con (khóa `OMP_THREAD_LIMIT=1` chống tranh chấp lõi)."""
    os.environ["OMP_THREAD_LIMIT"] = "1"
    doc_id = payload["doc_id"]
    doc_num = payload["doc_number"]
    pdf_path = payload["pdf_path"]
    max_pages = int(payload["max_pages"])
    keep_text = bool(payload.get("keep_text", True))
    try:
        rest = restore_pdf(Path(pdf_path).read_bytes(), max_pages=max_pages)
        bucket, reasons = evaluate_ocr_quality_gate(rest, doc_number=doc_num)
        rec: Dict[str, Any] = {
            "doc_id": doc_id,
            "effective_doc_id": payload.get("effective_doc_id", ""),
            "doc_number": doc_num,
            "source_portal": payload.get("source_portal", "vbpl_minio_ocr"),
            "source_url": payload.get("source_url", ""),
            "pdf_url": payload.get("pdf_url", ""),
            "pdf_path": pdf_path,
            "download_status": payload.get("download_status", "downloaded"),
            "match_mode": payload.get("match_mode", ""),
            "method": rest.get("method"),
            "pages": rest.get("pages", 0),
            "chars": rest.get("chars", 0),
            "vi_ratio_before": payload.get("vi_ratio_before", 0.0),
            "vi_ratio_after": rest.get("vi_ratio", 0.0),
            "broken_ratio_after": rest.get("broken_ratio", 0.0),
            "needs_human_review": rest.get("needs_human_review", False),
            "gate_bucket": bucket,
            "gate_reasons": reasons,
            "preview": str(rest.get("text") or "")[:180].replace("\n", " "),
        }
        if keep_text and bucket in ("accepted", "needs_review"):
            rec["full_text"] = rest.get("text", "")
        return rec
    except Exception as exc:
        return {
            "doc_id": doc_id,
            "effective_doc_id": payload.get("effective_doc_id", ""),
            "doc_number": doc_num,
            "source_portal": payload.get("source_portal", "vbpl_minio_ocr"),
            "pdf_path": pdf_path,
            "gate_bucket": "vision_residual",
            "gate_reasons": [f"ocr_exception:{type(exc).__name__}:{str(exc)[:100]}"],
            "pages": 0,
            "chars": 0,
        }


async def download_pdfs_via_vbpl(
    items: List[Dict[str, Any]],
    pdf_dir: Path,
    delay_sec: float = 0.15,
    concurrency: int = 6,
) -> Dict[str, Dict[str, Any]]:
    """Tải PDF gốc từ cổng công lập VBPL qua Next.js Server Action `getDownloadFiles` + MinIO gateway."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Dict[str, Any]] = {}
    to_fetch: List[Dict[str, Any]] = []

    for it in items:
        doc_id = str(it.get("doc_id") or "").strip()
        if not doc_id:
            continue
        target = pdf_dir / f"{doc_id}.pdf"
        if target.exists() and target.stat().st_size >= 1000 and b"%PDF" in target.read_bytes()[:1024]:
            results[doc_id] = {"status": "cached", "pdf_path": str(target), "size": target.stat().st_size}
            continue
        to_fetch.append(it)

    if not to_fetch:
        return results

    logger.info("Tải %d PDF từ cổng VBPL (song song=%d, có sẵn=%d)...", len(to_fetch), concurrency, len(results))
    sem = asyncio.Semaphore(max(1, concurrency))
    done_counter = 0

    async with httpx.AsyncClient(
        timeout=60.0,
        follow_redirects=True,
        headers={"User-Agent": _DEFAULT_UA},
        limits=httpx.Limits(max_connections=max(4, concurrency * 2), max_keepalive_connections=max(4, concurrency)),
    ) as client:
        action_hash = await _discover_get_files_action(client)

        async def _fetch_one(it: Dict[str, Any]) -> None:
            nonlocal done_counter
            doc_id = str(it.get("doc_id") or "").strip()
            target = pdf_dir / f"{doc_id}.pdf"
            page_url = f"https://vbpl.vn/van-ban/chi-tiet/van-ban--{quote(doc_id, safe='')}?tabs=tai-ve"
            last_status = "unknown"

            async with sem:
                for attempt in range(3):
                    try:
                        meta_resp = await client.post(
                            page_url,
                            headers={
                                "Accept": "text/x-component",
                                "Content-Type": "text/plain;charset=UTF-8",
                                "next-action": action_hash,
                                "Referer": page_url,
                                "Origin": "https://vbpl.vn",
                            },
                            content=json.dumps([doc_id, [1, 2, 4]]),
                        )
                        if meta_resp.status_code >= 500 or meta_resp.status_code == 429:
                            last_status = f"action_http_{meta_resp.status_code}"
                            await asyncio.sleep(1.0 * (attempt + 1))
                            continue
                        if meta_resp.status_code != 200:
                            results[doc_id] = {"status": f"action_http_{meta_resp.status_code}", "pdf_path": ""}
                            break

                        chosen = pick_best_pdf_file(_decode_next_action_files(meta_resp.text))
                        if not chosen:
                            results[doc_id] = {"status": "no_pdf_file", "pdf_path": ""}
                            break

                        fname = str(chosen.get("fileName") or "").strip()
                        dl_url = str(chosen.get("presignedUrl") or "").strip()
                        if not dl_url:
                            dl_url = f"{_VBPL_MINIO_BASE}/{quote(doc_id, safe='')}/{quote(fname, safe='')}/download"

                        dl = await client.get(dl_url)
                        if dl.status_code >= 500 or dl.status_code == 429:
                            last_status = f"download_http_{dl.status_code}"
                            await asyncio.sleep(1.0 * (attempt + 1))
                            continue
                        pdf_off = dl.content[:1024].find(b"%PDF") if dl.status_code == 200 else -1
                        if dl.status_code != 200 or pdf_off < 0:
                            results[doc_id] = {"status": f"download_invalid_{dl.status_code}", "pdf_path": ""}
                            break

                        # Một số tệp PDF cũ trên VBPL có ~20 byte rác trước `%PDF-` → cắt gọn cho sạch.
                        payload = dl.content[pdf_off:] if pdf_off > 0 else dl.content
                        tmp = target.with_suffix(".pdf.tmp")
                        tmp.write_bytes(payload)
                        tmp.replace(target)
                        results[doc_id] = {
                            "status": "downloaded",
                            "pdf_path": str(target),
                            "file_name": fname,
                            "size": len(payload),
                        }
                        break
                    except Exception as exc:
                        last_status = f"error:{type(exc).__name__}:{str(exc)[:80]}"
                        await asyncio.sleep(1.0 * (attempt + 1))
                else:
                    results[doc_id] = {"status": last_status, "pdf_path": ""}

                if delay_sec > 0:
                    await asyncio.sleep(delay_sec)

            done_counter += 1
            if done_counter % 50 == 0 or done_counter == len(to_fetch):
                ok_n = sum(1 for v in results.values() if v.get("status") in ("downloaded", "cached"))
                logger.info("Tiến độ tải PDF VBPL: %d/%d (thành công: %d)", done_counter, len(to_fetch), ok_n)

        await asyncio.gather(*(_fetch_one(it) for it in to_fetch))

    return results


def _load_done_ids(path: Path) -> Set[str]:
    done: Set[str] = set()
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done.add(str(json.loads(ln).get("doc_id") or ""))
                except json.JSONDecodeError:
                    pass
    return done


def run_vbpl_pdf_rescue(
    queue_path: Optional[Path] = None,
    pdf_dir: Path = RAW_PDFS_DIR,
    out_dir: Path = REPORTS_DIR,
    limit: int = 0,
    max_pages: int = 50,
    concurrency: int = 6,
    workers: int = 6,
    delay: float = 0.15,
    keep_text: bool = True,
) -> Dict[str, Any]:
    """Chạy trọn quy trình tải PDF gốc VBPL + OCR song song có checkpoint và cổng kiểm định 3 tầng."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if queue_path is None:
        cands = sorted(out_dir.glob("fallback_pdf_ocr_queue_*.jsonl"))
        if not cands:
            raise FileNotFoundError(f"Không tìm thấy fallback_pdf_ocr_queue_*.jsonl trong {out_dir}")
        queue_path = cands[-1]

    raw_items = [json.loads(ln) for ln in queue_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen: Set[str] = set()
    items = []
    for it in raw_items:
        did = str(it.get("doc_id") or "").strip()
        if did and did not in seen:
            seen.add(did)
            items.append(it)
    if limit > 0:
        items = items[:limit]

    results_path = out_dir / "pdf_rescue_results.jsonl"
    residual_path = out_dir / "vision_ocr_residual_queue.jsonl"
    done_ids = _load_done_ids(results_path)
    pending = [it for it in items if str(it.get("doc_id") or "") not in done_ids]

    dl_map = asyncio.run(download_pdfs_via_vbpl(pending, pdf_dir=pdf_dir, delay_sec=delay, concurrency=concurrency))
    bucket_counts: Counter = Counter()
    t0 = time.perf_counter()
    ocr_tasks: List[Dict[str, Any]] = []

    with open(results_path, "a", encoding="utf-8") as fout, open(residual_path, "a", encoding="utf-8") as fres:
        for it in pending:
            doc_id = str(it.get("doc_id") or "").strip()
            dl_info = dl_map.get(doc_id, {"status": "not_attempted", "pdf_path": ""})
            pdf_path = dl_info.get("pdf_path") or ""
            if not pdf_path or not Path(pdf_path).exists():
                rec = {
                    "doc_id": doc_id,
                    "effective_doc_id": it.get("effective_doc_id", ""),
                    "doc_number": str(it.get("doc_number") or ""),
                    "download_status": dl_info.get("status"),
                    "gate_bucket": "download_failed",
                    "gate_reasons": [dl_info.get("status", "missing_pdf")],
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                bucket_counts["download_failed"] += 1
                continue
            ocr_tasks.append(
                {
                    "doc_id": doc_id,
                    "effective_doc_id": it.get("effective_doc_id", ""),
                    "doc_number": str(it.get("doc_number") or ""),
                    "source_portal": "vbpl_minio_ocr",
                    "pdf_path": pdf_path,
                    "download_status": dl_info.get("status"),
                    "vi_ratio_before": it.get("vi_ratio", 0.0),
                    "max_pages": max_pages,
                    "keep_text": keep_text,
                }
            )

        if ocr_tasks:
            with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [pool.submit(_ocr_single_pdf_worker, t) for t in ocr_tasks]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    rec = fut.result()
                    bucket = rec["gate_bucket"]
                    bucket_counts[bucket] += 1
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    if bucket == "vision_residual":
                        fres.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fres.flush()
                    if idx % 25 == 0 or idx == len(ocr_tasks):
                        logger.info("Tiến độ OCR VBPL: %d/%d | %s", idx, len(ocr_tasks), dict(bucket_counts))

    return {
        "processed": len(pending),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "buckets": dict(bucket_counts),
        "results_path": str(results_path),
    }


# =============================================================================
# 3. TẢI BÙ VĂN BẢN RỖNG TỪ CỔNG TTĐT CHÍNH PHỦ (PDF KÝ SỐ + HTML/DOCX)
# =============================================================================

def _priority_rank(item: Dict[str, Any]) -> Tuple[int, int]:
    dn = str(item.get("doc_number") or "").upper()
    scope = item.get("scope", "central")
    m = _RE_YEAR.search(dn)
    yr = int(m.group(0)) if m else 0
    if scope != "central":
        tier = 5
    elif "NĐ-CP" in dn or "ND-CP" in dn:
        tier = 0
    elif "QH" in dn:
        tier = 1
    elif "QĐ-TTG" in dn or "QD-TTG" in dn:
        tier = 2
    elif "TT-" in dn or "TTLT" in dn:
        tier = 3
    else:
        tier = 4
    return (tier, -yr)


def _clean_title_tokens(text: str) -> Set[str]:
    s = _RE_TITLE_NOISE.sub("", (text or "").strip())
    s = re.sub(r"tài\s+liệu\s+đính\s+kèm", " ", s, flags=re.IGNORECASE)
    s = _RE_DATE_DMY.sub(" ", s)
    return {t for t in _RE_TOKEN.findall(s.lower()) if len(t) >= 2}


def _title_similarity(a: str, b: str) -> float:
    ta = _clean_title_tokens(a)
    tb = _clean_title_tokens(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    jac = inter / max(1, len(ta | tb))
    ov = inter / max(1, min(len(ta), len(tb)))
    return max(jac, ov * 0.85 if min(len(ta), len(tb)) >= 3 else jac)


def _extract_year(text: str) -> Optional[str]:
    m = _RE_YEAR.search(text or "")
    return m.group(0) if m else None


def parse_chinhphu_search_rows(html: str) -> List[Dict[str, str]]:
    """Tách các hàng kết quả lá từ bảng ASP.NET trên `vanban.chinhphu.vn/he-thong-van-ban`."""
    soup = BeautifulSoup(html or "", "html.parser")
    rows: List[Dict[str, str]] = []
    seen_hrefs: Set[str] = set()
    for tr in soup.find_all("tr"):
        if tr.find("tr"):
            continue
        tds = tr.find_all("td", recursive=False)
        if len(tds) < 3:
            continue
        doc_link = next((a for a in tr.find_all("a", href=True) if "docid=" in a["href"]), None)
        if not doc_link:
            continue
        href = urljoin(_CHINHPHU_BASE_URL, doc_link["href"])
        if href in seen_hrefs:
            continue
        seen_hrefs.add(href)

        col0 = tds[0].get_text(" ", strip=True)
        col1 = tds[1].get_text(" ", strip=True)
        col2 = tds[2].get_text(" ", strip=True)
        dm = _RE_DATE_DMY.search(col0)
        cand_num = col0[: dm.start()].strip() if dm else (col0.split()[0].strip() if col0.split() else "")
        cand_date = col1 or (dm.group(1) if dm else "")
        rows.append({"href": href, "doc_number": cand_num, "issued_date": cand_date, "title": col2})
    return rows


def pick_verified_chinhphu_match(
    target: Dict[str, Any],
    candidates: List[Dict[str, str]],
) -> Tuple[Optional[Dict[str, str]], str]:
    """Xác minh danh tính 2 lớp để chỉ nhận đúng văn bản cần tìm, cấm khớp chuỗi con hoặc lệch năm."""
    target_norm = normalize_doc_number(str(target.get("doc_number") or ""))
    if not target_norm:
        return None, "invalid_target_docnum"

    exact = [c for c in candidates if normalize_doc_number(c.get("doc_number") or "") == target_norm]
    if not exact:
        return None, "not_found"

    target_has_year = bool(_RE_YEAR.search(target_norm))
    target_year = _extract_year(str(target.get("issued_date") or "")) or _extract_year(target_norm)
    target_title = str(target.get("title") or "")

    if target_has_year and len(exact) == 1:
        return exact[0], "exact_unique"

    scored: List[Tuple[float, Dict[str, str]]] = []
    for c in exact:
        cand_year = _extract_year(c.get("issued_date") or "") or _extract_year(c.get("doc_number") or "")
        year_ok = bool(target_year and cand_year and target_year == cand_year)
        if target_year and cand_year and target_year != cand_year:
            continue
        sim = _title_similarity(target_title, c.get("title") or "")
        if year_ok or sim >= 0.30:
            scored.append(((1.0 if year_ok else 0.0) + sim, c))

    if not scored:
        return None, "ambiguous_year_or_title"
    scored.sort(key=lambda x: x[0], reverse=True)
    if len(scored) >= 2 and abs(scored[0][0] - scored[1][0]) < 0.05:
        return None, "ambiguous_tie"
    return scored[0][1], "verified_secondary"


def _extract_aspnet_form(html: str) -> Dict[str, str]:
    soup = BeautifulSoup(html or "", "html.parser")
    data: Dict[str, str] = {}
    for inp in soup.find_all("input"):
        name = inp.get("name")
        if not name:
            continue
        if "btn" in name.lower() and name != "ctrl_191017_163$btnSearch":
            continue
        data[name] = inp.get("value", "")
    return data


def _extract_pdf_links(detail_html: str) -> List[str]:
    soup = BeautifulSoup(detail_html or "", "html.parser")
    pdfs: List[str] = []
    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if ".pdf" in href.lower():
            full = urljoin(_CHINHPHU_BASE_URL, href)
            if full not in pdfs:
                pdfs.append(full)
    pdfs.sort(key=lambda u: (0 if "signed" in u.lower() else 1, 1 if "phuluc" in u.lower() else 0, len(u)))
    return pdfs


def extract_clean_chinhphu_html(html: str) -> str:
    """Trích vùng nội dung pháp luật sạch từ trang chi tiết HTML `vanban.chinhphu.vn`."""
    soup = BeautifulSoup(html or "", "html.parser")
    body = (
        soup.select_one(".detail-content")
        or soup.select_one("#divContent")
        or soup.select_one(".content-detail")
        or soup.select_one(".doc-detail-content")
    )
    if body is None:
        candidates = []
        for div in soup.find_all("div"):
            txt = div.get_text(" ", strip=True)
            if len(txt) >= 500 and ("Điều 1" in txt or "CỘNG HÒA XÃ HỘI" in txt.upper() or "QUYẾT ĐỊNH" in txt.upper()):
                candidates.append((len(txt), div))
        if not candidates:
            return ""
        candidates.sort(key=lambda x: x[0])
        body = candidates[0][1]

    for tag in body.find_all(["script", "style", "noscript", "nav", "header", "footer"]):
        tag.decompose()
    tables_to_markdown(body)
    return clean_boilerplate(normalize_unicode(body.get_text("\n", strip=True)), keep_preamble=True).strip()


def extract_docx_bytes_text(docx_bytes: bytes) -> str:
    """Đọc toàn văn `.docx` thuần bằng thư viện chuẩn Python (`zipfile` + XML), không cần gói ngoài."""
    try:
        with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
            root = ET.fromstring(zf.read("word/document.xml"))
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paras = [
            "".join(t.text for t in p.findall(".//w:t", ns) if t.text).strip()
            for p in root.findall(".//w:p", ns)
        ]
        return clean_boilerplate(normalize_unicode("\n".join(p for p in paras if p)), keep_preamble=True).strip()
    except Exception:
        return ""


def run_chinhphu_empty_rescue(
    input_path: Optional[Path] = None,
    scope: str = "central",
    pdf_dir: Path = RAW_PDFS_DIR,
    out_dir: Path = REPORTS_DIR,
    limit: int = 0,
    max_pages: int = 80,
    workers: int = 4,
    delay: float = 0.35,
    keep_text: bool = True,
) -> Dict[str, Any]:
    """Tra cứu và tải bù văn bản thật sự rỗng từ `vanban.chinhphu.vn` (PDF ký số + fallback HTML/DOCX)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    if input_path is None:
        cands = sorted(out_dir.glob("truly_empty_docs_need_external_*.jsonl"))
        if not cands:
            raise FileNotFoundError(f"Không tìm thấy truly_empty_docs_need_external_*.jsonl trong {out_dir}")
        input_path = cands[-1]

    items = [json.loads(ln) for ln in input_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if scope == "central":
        items = [it for it in items if it.get("scope") == "central"]
    elif scope == "core":
        items = [it for it in items if _priority_rank(it)[0] <= 3]
    items.sort(key=_priority_rank)
    if limit > 0:
        items = items[:limit]

    results_path = out_dir / "chinhphu_rescue_results.jsonl"
    residual_path = out_dir / "vision_ocr_residual_queue.jsonl"
    done_ids = _load_done_ids(results_path)
    pending = [it for it in items if str(it.get("doc_id") or "") not in done_ids]

    t0 = time.perf_counter()
    counts: Counter = Counter()
    ocr_queue: List[Dict[str, Any]] = []

    with open(results_path, "a", encoding="utf-8") as fout, open(residual_path, "a", encoding="utf-8") as fres:
        with httpx.Client(timeout=35.0, follow_redirects=True, headers={"User-Agent": _DEFAULT_UA}) as client:
            form_state = _extract_aspnet_form(client.get(_CHINHPHU_SEARCH_URL).text)

            for idx, it in enumerate(pending, 1):
                doc_id = str(it.get("doc_id") or "").strip()
                eff_id = str(it.get("effective_doc_id") or "").strip()
                doc_num = str(it.get("doc_number") or "").strip()
                if not doc_num or len(doc_num) < 3:
                    counts["skipped_no_docnum"] += 1
                    continue
                if idx % 40 == 1 and idx > 1:
                    try:
                        form_state = _extract_aspnet_form(client.get(_CHINHPHU_SEARCH_URL).text)
                    except Exception:
                        pass

                try:
                    search_kw = re.sub(r"\s*\([^)]*tạm\s*nhập[^)]*\)", "", doc_num, flags=re.IGNORECASE).strip()
                    search_kw = search_kw.replace("\u00d0", "Đ").replace("\u00f0", "đ")
                    payload = dict(form_state)
                    payload["ctrl_191017_163$txtSearchKeyword"] = search_kw or doc_num
                    payload["ctrl_191017_163$btnSearch"] = "Tìm kiếm"
                    resp = client.post(_CHINHPHU_SEARCH_URL, data=payload)
                    if resp.status_code != 200:
                        form_state = _extract_aspnet_form(client.get(_CHINHPHU_SEARCH_URL).text)
                        counts["search_error"] += 1
                        fout.write(json.dumps({"doc_id": doc_id, "effective_doc_id": eff_id, "doc_number": doc_num, "gate_bucket": f"search_http_{resp.status_code}"}, ensure_ascii=False) + "\n")
                        fout.flush()
                        continue

                    new_state = _extract_aspnet_form(resp.text)
                    if new_state.get("__VIEWSTATE"):
                        form_state = new_state

                    cands = parse_chinhphu_search_rows(resp.text)
                    matched, match_mode = pick_verified_chinhphu_match(it, cands)
                    if not matched:
                        counts[match_mode] += 1
                        fout.write(json.dumps({"doc_id": doc_id, "effective_doc_id": eff_id, "doc_number": doc_num, "source_portal": "vanban.chinhphu.vn", "gate_bucket": match_mode, "candidates_seen": len(cands)}, ensure_ascii=False) + "\n")
                        fout.flush()
                        if delay > 0:
                            time.sleep(delay)
                        continue

                    detail_resp = client.get(matched["href"])
                    pdf_links = _extract_pdf_links(detail_resp.text)
                    if not pdf_links:
                        # Thử bóc trực tiếp HTML / DOCX sạch ngay trong một lượt gọi
                        text = extract_clean_chinhphu_html(detail_resp.text)
                        method = "html_clean"
                        if len(text) < 400:
                            dsoup = BeautifulSoup(detail_resp.text, "html.parser")
                            dlinks = [urljoin(_CHINHPHU_BASE_URL, a["href"]) for a in dsoup.find_all("a", href=True) if a["href"].lower().endswith(".docx")]
                            if dlinks:
                                dr = client.get(dlinks[0])
                                if dr.status_code == 200 and dr.content[:2] == b"PK":
                                    dtxt = extract_docx_bytes_text(dr.content)
                                    if len(dtxt) > len(text):
                                        text, method = dtxt, "docx_native"
                        vi = compute_vi_ratio(text) or 0.0
                        bucket, reasons = evaluate_ocr_quality_gate({"text": text, "vi_ratio": vi, "broken_ratio": 0.0}, doc_number=doc_num)
                        if bucket == "accepted":
                            counts["html_docx_accepted"] += 1
                            out_rec: Dict[str, Any] = {
                                "doc_id": doc_id, "effective_doc_id": eff_id, "doc_number": doc_num,
                                "source_portal": "vanban.chinhphu.vn", "source_url": matched["href"], "pdf_path": "",
                                "match_mode": match_mode, "method": method, "chars": len(text),
                                "vi_ratio_after": round(vi, 4), "broken_ratio_after": 0.0,
                                "gate_bucket": bucket, "gate_reasons": reasons, "preview": text[:180].replace("\n", " "),
                            }
                            if keep_text:
                                out_rec["full_text"] = text
                            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        else:
                            counts["no_pdf_on_detail"] += 1
                            fout.write(json.dumps({"doc_id": doc_id, "effective_doc_id": eff_id, "doc_number": doc_num, "source_portal": "vanban.chinhphu.vn", "source_url": matched["href"], "gate_bucket": "no_pdf_on_detail"}, ensure_ascii=False) + "\n")
                        fout.flush()
                        if delay > 0:
                            time.sleep(delay)
                        continue

                    target_pdf = pdf_dir / f"{doc_id}.pdf"
                    dl_url = pdf_links[0]
                    if not (target_pdf.exists() and target_pdf.stat().st_size >= 1000 and b"%PDF" in target_pdf.read_bytes()[:1024]):
                        dl = client.get(dl_url)
                        pdf_off = dl.content[:1024].find(b"%PDF") if dl.status_code == 200 else -1
                        if dl.status_code != 200 or pdf_off < 0:
                            counts["pdf_download_failed"] += 1
                            fout.write(json.dumps({"doc_id": doc_id, "effective_doc_id": eff_id, "doc_number": doc_num, "source_portal": "vanban.chinhphu.vn", "source_url": matched["href"], "pdf_url": dl_url, "gate_bucket": f"pdf_download_invalid_{dl.status_code}"}, ensure_ascii=False) + "\n")
                            fout.flush()
                            continue
                        pdf_bytes = dl.content[pdf_off:] if pdf_off > 0 else dl.content
                        tmp = target_pdf.with_suffix(".pdf.tmp")
                        tmp.write_bytes(pdf_bytes)
                        tmp.replace(target_pdf)

                    ocr_queue.append(
                        {
                            "doc_id": doc_id, "effective_doc_id": eff_id, "doc_number": doc_num,
                            "source_portal": "vanban.chinhphu.vn", "source_url": matched["href"],
                            "pdf_url": dl_url, "pdf_path": str(target_pdf),
                            "match_mode": match_mode, "max_pages": max_pages, "keep_text": keep_text,
                        }
                    )
                    counts["pdf_downloaded"] += 1
                except Exception as exc:
                    counts["error"] += 1
                    fout.write(json.dumps({"doc_id": doc_id, "effective_doc_id": eff_id, "doc_number": doc_num, "source_portal": "vanban.chinhphu.vn", "gate_bucket": f"error:{type(exc).__name__}", "gate_reasons": [str(exc)[:120]]}, ensure_ascii=False) + "\n")
                    fout.flush()
                if delay > 0:
                    time.sleep(delay)

        if ocr_queue:
            with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [pool.submit(_ocr_single_pdf_worker, item) for item in ocr_queue]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    bucket = rec["gate_bucket"]
                    counts[f"ocr_{bucket}"] += 1
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    if bucket == "vision_residual":
                        fres.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fres.flush()

    return {"scope": scope, "checked": len(pending), "elapsed_sec": round(time.perf_counter() - t0, 1), "counts": dict(counts)}


def run_chinhphu_html_salvage(results_path: Path = REPORTS_DIR / "chinhphu_rescue_results.jsonl", delay: float = 0.2) -> Dict[str, Any]:
    """Vớt bổ sung toàn văn HTML/DOCX cho mọi dòng `no_pdf_on_detail` đã ghi trước đó."""
    if not results_path.exists():
        return {"checked": 0, "counts": {}}
    rows = [json.loads(ln) for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    accepted_ids = {str(r.get("doc_id")) for r in rows if r.get("gate_bucket") == "accepted"}
    uniq = {
        str(r["doc_id"]): r
        for r in rows
        if r.get("gate_bucket") == "no_pdf_on_detail" and r.get("source_url") and str(r.get("doc_id")) not in accepted_ids
    }
    counts: Counter = Counter()
    with open(results_path, "a", encoding="utf-8") as fout:
        with httpx.Client(timeout=25.0, follow_redirects=True, headers={"User-Agent": _DEFAULT_UA}) as client:
            for r in uniq.values():
                doc_id, doc_num, url = str(r["doc_id"]), str(r.get("doc_number") or ""), str(r["source_url"])
                try:
                    resp = client.get(url)
                    if resp.status_code != 200:
                        counts[f"http_{resp.status_code}"] += 1
                        continue
                    text = extract_clean_chinhphu_html(resp.text)
                    method = "html_clean"
                    if len(text) < 400:
                        soup = BeautifulSoup(resp.text, "html.parser")
                        dlinks = [urljoin(_CHINHPHU_BASE_URL, a["href"]) for a in soup.find_all("a", href=True) if a["href"].lower().endswith(".docx")]
                        if dlinks:
                            dr = client.get(dlinks[0])
                            if dr.status_code == 200 and dr.content[:2] == b"PK":
                                dtxt = extract_docx_bytes_text(dr.content)
                                if len(dtxt) > len(text):
                                    text, method = dtxt, "docx_native"
                    vi = compute_vi_ratio(text) or 0.0
                    bucket, reasons = evaluate_ocr_quality_gate({"text": text, "vi_ratio": vi, "broken_ratio": 0.0}, doc_number=doc_num)
                    counts[bucket] += 1
                    if bucket == "accepted":
                        fout.write(
                            json.dumps(
                                {
                                    "doc_id": doc_id, "effective_doc_id": r.get("effective_doc_id", ""), "doc_number": doc_num,
                                    "source_portal": "vanban.chinhphu.vn", "source_url": url, "pdf_path": "",
                                    "method": method, "chars": len(text), "vi_ratio_after": round(vi, 4),
                                    "broken_ratio_after": 0.0, "gate_bucket": bucket, "gate_reasons": reasons,
                                    "preview": text[:180].replace("\n", " "), "full_text": text,
                                },
                                ensure_ascii=False,
                            ) + "\n"
                        )
                        fout.flush()
                except Exception as exc:
                    counts[f"err:{type(exc).__name__}"] += 1
                if delay > 0:
                    time.sleep(delay)
    return {"checked": len(uniq), "counts": dict(counts)}


# =============================================================================
# 4. DỰNG SHARD BỔ SUNG KHÔNG XÂM PHẠM (OVERLAY)
# =============================================================================

def load_accepted_rescues(
    jsonl_paths: Iterable[Path],
    include_needs_review: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Nạp các bản cứu đạt chuẩn từ các tệp JSONL, khử trùng theo `doc_id` (giữ bản dài nhất)."""
    allowed = {"accepted", "needs_review"} if include_needs_review else {"accepted"}
    rescued: Dict[str, Dict[str, Any]] = {}
    for p in jsonl_paths:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if rec.get("gate_bucket") not in allowed:
                continue
            text = str(rec.get("full_text") or "").strip()
            did = str(rec.get("doc_id") or "").strip()
            if not did or len(text) < 200:
                continue
            prev = rescued.get(did)
            if prev is None or len(text) > len(str(prev.get("full_text") or "")):
                rescued[did] = rec
    return rescued


def build_overlay_record(base_raw: Dict[str, Any], rescue_rec: Dict[str, Any]) -> Dict[str, Any]:
    """Ghép toàn văn sạch đã cứu vào trọn vẹn metadata gốc của bản ghi shard."""
    out = dict(base_raw)
    clean_text = str(rescue_rec.get("full_text") or "").strip()
    out["text"] = clean_text
    out["full_text"] = clean_text
    out["html_raw"] = ""
    out["html_status"] = "VALID"
    out["ocr_status"] = "DONE"
    out["content_source"] = "fallback_pdf_ocr"
    out["rescued_from"] = str(rescue_rec.get("source_portal") or "vbpl_minio_ocr")
    out["local_pdf_path"] = str(rescue_rec.get("pdf_path") or "")
    out["rescued_vi_ratio"] = rescue_rec.get("vi_ratio_after")
    out["rescued_broken_ratio"] = rescue_rec.get("broken_ratio_after")
    out["rescued_method"] = rescue_rec.get("method")
    if rescue_rec.get("source_url"):
        out["rescued_source_url"] = rescue_rec["source_url"]
    return out


def merge_rescues_into_overlay(
    shards_dir: Path = RAW_SHARDS_DIR,
    rescue_map: Optional[Dict[str, Dict[str, Any]]] = None,
    out_path: Optional[Path] = None,
    reports_dir: Path = REPORTS_DIR,
    include_needs_review: bool = False,
) -> Dict[str, Any]:
    """Đọc chỉ đọc 161 shard gốc để ghép metadata và ghi tệp overlay `.jsonl.gz` đạt `evaluate_record_gate`."""
    if rescue_map is None:
        rescue_map = load_accepted_rescues(
            [reports_dir / "pdf_rescue_results.jsonl", reports_dir / "chinhphu_rescue_results.jsonl"],
            include_needs_review=include_needs_review,
        )
    if out_path is None:
        out_path = shards_dir / OVERLAY_FILENAME
    if not rescue_map:
        return {"input_accepted": 0, "written_passed_gate": 0, "out_path": str(out_path)}

    target_ids: Set[str] = set(rescue_map.keys())
    found_base: Dict[str, Dict[str, Any]] = {}
    orig_shards = sorted(p for p in shards_dir.glob("crawl_pages_*.jsonl.gz") if p.name != OVERLAY_FILENAME)
    for sh in orig_shards:
        for raw in safe_read_jsonl(str(sh)):
            did = str(raw.get("doc_id") or raw.get("item_id") or "").strip()
            if did in target_ids and did not in found_base:
                found_base[did] = raw
        if len(found_base) == len(target_ids):
            break

    stats: Counter = Counter()
    written_rows: List[Dict[str, Any]] = []
    for did, rescue_rec in rescue_map.items():
        base = found_base.get(did) or {
            "item_id": did,
            "doc_id": did,
            "doc_number": rescue_rec.get("doc_number", ""),
            "title": rescue_rec.get("title", ""),
        }
        merged = build_overlay_record(base, rescue_rec)
        ev = evaluate_record_gate(merged)
        if not ev["passed"]:
            stats[f"rejected_by_gate:{ev['reject_reason']}"] += 1
            continue
        written_rows.append(merged)
        stats[f"written:{merged['rescued_from']}"] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".gz.tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        for row in written_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(out_path)

    return {
        "input_accepted": len(rescue_map),
        "matched_base_metadata": len(found_base),
        "written_passed_gate": len(written_rows),
        "out_path": str(out_path),
        "breakdown": dict(stats),
    }
