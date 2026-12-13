# VietLawBERT

**Hệ thống học biểu diễn Matryoshka theo cấu trúc phân cấp và truy xuất lai dẫn hướng bởi đồ thị tri thức dị thể (HIN) cho Văn bản Quy phạm Pháp luật Việt Nam.**

VietLawBERT nối tiếp hướng nghiên cứu của VNLawBERT (Chau et al., NICS 2020 — nền BERT-Base/mBERT, trọng số không công khai), giải quyết đồng thời bốn bài toán của hệ thống hỏi đáp pháp lý tiếng Việt: bảo toàn ngữ cảnh phân cấp 7 tầng khi cắt đoạn, giảm chi phí lưu trữ vector bằng Matryoshka Representation Learning (MRL), khai phá mẫu đối lập khó từ đồ thị pháp lý không rò rỉ tập đánh giá, và truy xuất đa bước kết hợp cập nhật hiệu lực theo thời gian.

---

## 1. Kiến trúc hệ thống (5 pha dữ liệu và 4 tầng truy xuất)

### Luồng xử lý 5 pha đầu-cuối

```text
Pha 1: Thu thập         Pha 2: Tiền xử lý & Nạp kho        Pha 3: Đồ thị HIN
vbpl.vn (633 shard)  -> AST Parser (7 tầng) + OCR/HTML  -> Neo4j (22 loại quan hệ)
(Scrapy + Playwright)   + TextGate + Khử trùng ID          LawDocument / Article / Chunk
                                |
          +---------------------+---------------------+
          v                     v                     v
      MongoDB (toàn văn)   Qdrant (Dense MRL)   Elasticsearch (BM25)
                                                      |
Pha 4: Huấn luyện MRL (7 backbone + 3 biến thể)  <----+
HIN-RWR Hard Negatives + Hierarchy-Aware InfoNCE (d ∈ {64, 128, 256, 512, 768, 1024})
          |
          v
Pha 5: Truy xuất lai 4 tầng + Kiểm chuẩn RQ1–RQ4 + Giao diện Gradio / MCP
```

### Động cơ truy xuất lai 4 tầng (`src/rag/retriever.py`)

1. **Tầng 1 — Recall mở (Sparse + Dense + RRF):** Tìm song song từ khóa pháp lý trên Elasticsearch (BM25) và ngữ nghĩa 256 chiều trên Qdrant, hợp nhất bằng Reciprocal Rank Fusion (`k = 60`). Mặc định không lọc cứng `must_be_effective=True` ở tầng này để tránh loại sớm các văn bản gốc bị sửa đổi một phần hoặc làm mỏ neo lịch sử.
2. **Tầng 2 — Tái xếp hạng Cross-Encoder:** Dùng `BAAI/bge-reranker-v2-m3` (`bfloat16`, `max_length=1024`, thang xác suất Sigmoid `[0, 1]`) chấm lại ứng viên Top-50 để tinh chỉnh thứ hạng mỏ neo trước khi mở rộng đồ thị.
3. **Tầng 3A — Mở rộng tham chiếu có kiểm soát (Grounded-Bridge CE / Weighted-RRF):** Duyệt một bước trên Neo4j theo 4 quan hệ dẫn chiếu sạch (`QUY_DINH_CHI_TIET_HUONG_DAN`, `DAN_CHIEU`, `VIEN_DAN`, `SUA_DOI_BO_SUNG`, loại bỏ `CAN_CU_BAN_HANH` và chặn nút bậc cao `max_hub_degree`). Mỗi văn bản hàng xóm lấy đúng 1 đoạn tốt nhất và chấm công bằng cùng thang Sigmoid `[0, 1]` với ứng viên Tầng 2.
4. **Tầng 3B — Toán tử thời gian tất định:** Tra cứu trực tiếp các cạnh `THAY_THE`, `BAI_BO`, `SUA_DOI_BO_SUNG` cho nhóm mỏ neo Top-5. Nếu văn bản cũ đã hết hiệu lực, hệ thống gắn cờ cảnh báo tường minh và chèn đoạn liên quan nhất từ văn bản thay thế (chỉ chèn khi đạt ngưỡng điểm Cross-Encoder và văn bản thay thế có toàn văn trong kho; nếu không có toàn văn thì báo khuyết trung thực).

---

## 2. Bản đồ liên kết giữa các module (`src/`)

Bảng dưới đây ghi rõ đầu vào, đầu ra và điểm kết nối của từng gói mã nguồn để dễ bảo trì và mở rộng về sau:

| Tầng / Gói | Tệp chính | Nhiệm vụ | Đầu ra nối sang |
| --- | --- | --- | --- |
| Cấu hình & Định danh | `src/configs/config.py`, `paths.py`, `global_id.py`, `logging_config.py` | Tải `.env`, quản lý đường dẫn đa hệ điều hành, chuẩn hóa `doc_number` và `canonical_doc_id` (tách riêng văn bản địa phương, VBHN, văn bản thiếu năm theo `is_collision_prone`) | Toàn bộ các pha |
| Pha 1 — Thu thập | `src/crawler/shard_runner.py`, `spiders/law_spider.py`, `spiders/rescue_spider.py`, `appendix_download.py`, `ocr_runner.py` | Cào phân mảnh `vbpl.vn`, khử trùng theo số hiệu, tải phụ lục và chạy OCR cục bộ (Tesseract) cho PDF ảnh | `src/preprocess/`, `src/pipeline/` |
| Pha 2a — Tiền xử lý | `src/preprocess/html_to_md.py`, `text_cleaner.py`, `ast_parser.py`, `legacy_font_restore.py`, `pdf_restore.py`, `ocr_clean.py`, `appendix_extract.py` | Chuyển HTML/PDF/DOCX thành văn bản sạch, khôi phục bảng mã cũ (TCVN3/VNI), phân tích cây cấu trúc 7 tầng (Phần → Chương → Mục → Tiểu mục → Điều → Khoản → Điểm) | `src/quality/`, `src/pipeline/` |
| Pha 2b — Kiểm toán dữ liệu | `src/quality/corpus_audit/` (`audit_corpus.py`, `corpus_gate.py`, `detectors.py`, `parser_sanity.py`), `pipeline_verifier.py`, `database_inspection.py` | Chấm 3 cổng chất lượng văn bản, kiểm tra bất biến cấu trúc AST, xác minh đồng bộ khóa toàn cục giữa 4 CSDL | `src/pipeline/`, báo cáo kiểm toán |
| Pha 2c — Nạp đa kho & Hợp nhất | `src/pipeline/ingest_pipeline.py`, `corpus_rescue.py`, `src/artifacts/canonical.py`, `merge.py` | Đưa toàn văn vào MongoDB, đoạn văn vào Elasticsearch và vector vào Qdrant; lưu vết hợp nhất giữa các lô thu thập | `src/database/`, `src/rag/` |
| Pha 3 — Đồ thị HIN | `src/database/build_hin_graph.py`, `cypher_templates.py`, `neo4j_client.py`, `qdrant_client.py`, `mongo_client.py` | Dựng đồ thị Neo4j (`LawDocument`, `Article`, `Chunk`, `LEGAL_RELATION`), giữ siêu dữ liệu và cạnh Lược đồ kể cả với văn bản chưa có toàn văn (`has_full_text=False`) | `src/training/`, `src/rag/`, `src/mcp_servers/` |
| Pha 4 — Huấn luyện MRL | `src/training/compute_graph_embeddings.py`, `generate_hin_triplets.py`, `train_mrl.py` | Tính nhúng đồ thị 128 chiều, khai phá bộ ba học tương phản theo chiến lược `hin` / `bm25` / `random` (0% rò rỉ sang VLQA), tinh chỉnh 7 mô hình nền tảng và 3 biến thể với hàm mất mát MRL phân cấp | `outputs/models/`, `src/rag/`, `src/benchmark/` |
| Pha 5a — Truy xuất & Sinh câu trả lời | `src/rag/es_retriever.py`, `retriever.py`, `generator.py` | Thực thi truy xuất 4 tầng và tầng sinh có kiểm soát đa nút LLM (hỗ trợ failover OpenAI-compatible, trích dẫn điều khoản và từ chối khi thiếu căn cứ) | `src/benchmark/`, `src/demo/`, `src/mcp_servers/` |
| Pha 5b — Kiểm chuẩn & Thống kê | `src/benchmark/evaluate_rqs.py`, `evaluate_rrf.py`, `rerank_gate.py`, `vlqa_eval.py`, `build_multihop_subset.py`, `llm_judge.py`, `splits.py`, `stats_utils.py` | Chạy bảng đối chứng tổng hợp, RQ1–RQ4, kiểm chuẩn Phương án A (`rerank_gate`), quét trọng số `w` trên tập `dev`, đánh giá độc lập trên `test` kèm Paired t-test, Wilcoxon và Bootstrap 95% CI | `outputs/benchmark/results/*.csv` |
| Giao diện & Tích hợp | `src/demo/` (Gradio UI), `src/mcp_servers/` (3 server MCP), `src/cli/`, `main.py`, `scripts/` | Giao diện hỏi đáp kèm xem nguồn đối chứng, công cụ MCP cho agent và CLI điều phối theo pha | Người dùng cuối & AI Agents |

---

## 3. Cài đặt và khả năng chạy đa hệ điều hành

Mã nguồn dùng `pathlib.Path` xuyên suốt `src/configs/paths.py` và tải cấu hình qua `.env`, tương thích với **Linux**, **macOS** và **Windows 10/11**. Yêu cầu Python 3.11–3.12 và Docker Desktop / Docker Engine.

### Bước 1: Tạo môi trường Python và cài gói phụ thuộc

**Linux / macOS (Bash):**
```bash
git clone <repo-url> vietlawbert && cd vietlawbert
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m playwright install chromium
```

**Windows (PowerShell):**
```powershell
git clone <repo-url> vietlawbert; cd vietlawbert
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
python -m playwright install chromium
```

### Bước 2: Khởi chạy 4 cơ sở dữ liệu bằng Docker Compose

```bash
docker compose up -d qdrant elasticsearch neo4j db redis
```

> Trong `docker-compose.yml`, dịch vụ `db` là MongoDB. Kiểm tra kết nối cả 4 kho bằng lệnh `python main.py --phase check`.

### Bước 3: Thiết lập tệp `.env`

```bash
cp .env.example .env    # Windows PowerShell: Copy-Item .env.example .env
```

Điền các nhóm biến sau vào `.env` (tệp `.env` nằm trong `.gitignore`, không đưa lên Git):

| Nhóm biến | Vai trò |
| --- | --- |
| `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` | Kết nối đồ thị tri thức Neo4j |
| `QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_COLLECTION_NAME` | Kho vector dày Qdrant |
| `ES_HOST`, `ES_INDEX_NAME` | Kho chỉ mục từ khóa Elasticsearch (BM25) |
| `MONGO_URI`, `MONGO_DB_NAME` | Kho lưu toàn văn và siêu dữ liệu MongoDB |
| `DATA_STORAGE_ROOT`, `VLQA_DIR` | Thư mục chứa dữ liệu thô (`data/`) và bộ VLQA (`train.json`, `legal_corpus.json`) |
| `EMBED_DEVICE`, `BASE_MODEL_NAME`, `HF_TOKEN` | Thiết bị tính toán (`cpu`/`cuda`), mô hình nền (`BAAI/bge-m3`), token Hugging Face (tùy chọn để tránh giới hạn tốc độ tải) |
| `EVAL_API_KEY`, `EVAL_API_BASE`, `EVAL_MODEL` | API tương thích OpenAI cho LLM-as-Judge (RQ4) và sinh câu hỏi đa bước |
| `PRIMARY_LLM_*`, `FALLBACK_LLM_*`, `ROUTER_LLM_*` | Chuỗi mô hình ngôn ngữ tầng sinh RAG (tự động chuyển dự phòng khi lỗi mạng/giới hạn) |

---

## 4. Hướng dẫn vận hành

### Chạy từng pha cục bộ

```bash
python main.py --phase check        # Kiểm tra kết nối 4 CSDL
python main.py --phase crawl        # Pha 1: Thu thập VBQPPL (không cần GPU)
python main.py --phase ingest       # Pha 2: Phân tích AST, cắt đoạn và nạp kho (cần GPU để nhúng nhanh)
python main.py --phase graph        # Pha 3: Dựng đồ thị HIN trên Neo4j
python main.py --phase train        # Pha 4: Khai phá bộ ba và huấn luyện MRL
python main.py --phase benchmark    # Pha 5: Chạy bộ kiểm chuẩn RQ1–RQ4
python main.py --ask "Vượt đèn đỏ xe máy phạt bao nhiêu?" --top-k 5
```

### Chạy trọn bộ thực nghiệm trên máy chủ GPU (`scripts/run_all_experiments.sh`)

Script tự nhận diện VRAM GPU khả dụng (từ 16 GB trở lên như RTX 5060 Ti / RTX 4090 / A100) để đặt `batch_size` phù hợp và ghi nhật ký vào `outputs/logs/experiments/`:

```bash
# Chạy huấn luyện và đánh giá trên dữ liệu 4 CSDL đã nạp sẵn
BUILD_DATA=0 bash scripts/run_all_experiments.sh cuda

# Chạy từ đầu (thu thập -> nạp kho -> dựng đồ thị -> huấn luyện -> đánh giá)
BUILD_DATA=1 bash scripts/run_all_experiments.sh cuda
```

Triển khai tự động lên máy chủ GPU thuê từ máy cá nhân:
```bash
bash scripts/auto_cloud_runner.sh <IP> <PORT> <USER> <PASS>
```

### Chạy giao diện thử nghiệm Gradio và MCP Server

```bash
python -m src.demo.app                  # Giao diện web hỏi đáp kèm nguồn trích dẫn
python -m src.mcp_servers.server        # Máy chủ MCP (retrieval, graph, validator)
```

---

## 5. Kiểm thử tự động

Bộ kiểm thử nằm trong `tests/` (`unit`, `system`, `model`), toàn bộ kiểm thử đơn vị chỉ dùng dữ liệu tổng hợp để bảo vệ tính độc lập của bộ đánh giá:

```bash
# Linux / macOS (tắt autoload plugin bên thứ ba nếu môi trường có cài deepeval/sentry)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q tests/unit tests/system/test/retrieval_ir tests/system/test/global_id

# Windows PowerShell
$env:PYTHONPATH="src"; $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
python -m pytest -q tests/unit tests/system/test/retrieval_ir tests/system/test/global_id
```

Trạng thái kiểm thử mới nhất (cập nhật 13/12/2026 trên môi trường Python 3.12): **171 đạt, 0 lỗi** (2 bài tự động bỏ qua khi thiếu dữ liệu ngoài hoặc gói tùy chọn `python-docx`).

---

## 6. Khung kết quả thực nghiệm (Cập nhật tiến độ Q1)

Các bảng dưới đây tách bạch rõ số liệu đã kiểm chứng từ tệp CSV đầu ra (`outputs/benchmark/results/`) và các ô đang chờ hoàn tất từ cụm thực nghiệm cuối cùng trên GPU.

### 6.1. Quy mô kho dữ liệu đã kiểm toán (4 CSDL đồng bộ)

| Kho lưu trữ | Thành phần | Số lượng đã xác minh |
| --- | --- | --- |
| MongoDB | Văn bản hợp lệ sau làm sạch và khử trùng | `154.241` văn bản |
| Qdrant | Vector nhúng phân đoạn (`bge-m3`) | `6.737.312` vector |
| Elasticsearch | Chỉ mục văn bản BM25 | `6.737.312` phân đoạn |
| Neo4j (HIN) | Nút `LawDocument` / `Article` / `Chunk` | `159.150` / `1.147.691` / `7.173.307` |
| Neo4j (HIN) | Cạnh quan hệ pháp lý `LEGAL_RELATION` (22 loại) | `1.223.769` cạnh |

### 6.2. Bảng đối chứng tổng hợp mô hình nhúng trên `vietlawbench_vlqa` (`master_baseline_comparison.csv`)

| Mô hình nền tảng | Chế độ | Chiều `d` | Hit@1 | Hit@10 | MRR@10 | NDCG@10 |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `bge-m3 (RQ1 BM25-neg)` | Tinh chỉnh MRL | 1024 | 0,4000 | 0,6700 | 0,4749 | **0,5039** |
| `bge-m3 (RQ2 FlatMRL)` | Tinh chỉnh MRL | 1024 | 0,3800 | 0,6600 | 0,4671 | 0,5016 |
| `BAAI/bge-m3 (HIN-neg)` | Tinh chỉnh MRL | 1024 | 0,3800 | 0,6550 | 0,4607 | 0,4933 |
| `intfloat/multilingual-e5-large` | Zero-shot | 1024 | 0,3600 | 0,6350 | 0,4525 | 0,4843 |
| `BAAI/bge-m3` | Zero-shot | 1024 | 0,3200 | 0,6300 | 0,4271 | 0,4669 |
| `intfloat/multilingual-e5-base` | Zero-shot | 768 | 0,3500 | 0,6300 | 0,4300 | 0,4651 |
| `BAAI/bge-m3 (HIN-neg)` | Tinh chỉnh MRL | 256 | 0,3400 | 0,5650 | 0,4151 | 0,4387 |
| `bkai-foundation-models/vietnamese-bi-encoder` | Zero-shot | 768 | 0,2750 | 0,5550 | 0,3696 | 0,4039 |
| `BM25 (Elasticsearch)` | Từ khóa | — | 0,3000 | 0,4850 | 0,3654 | 0,3841 |
| `vinai/phobert-base-v2` | Zero-shot | 768 | 0,2150 | 0,4500 | 0,2891 | 0,3162 |
| `mBERT (đại diện nền VNLawBERT)` | Zero-shot | 768 | 0,0950 | 0,2850 | 0,1549 | 0,1785 |

### 6.3. RQ1 — Hiệu quả khai phá mẫu đối lập từ đồ thị HIN (`rq1_negative_mining_comparison.csv`)

| Chiến lược chọn mẫu đối lập | Mean NDCG@10 | Kiểm định thống kê (`p-value`) |
| --- | :---: | --- |
| BM25 Hard Negatives | 0,2994 | Mốc đối chứng |
| **HIN-RWR Guided (Đề xuất)** | **0,4413** | `p = 2,44e-04 < 0,01` (khác biệt có ý nghĩa thống kê) |

### 6.4. RQ2 — Biên đánh đổi Pareto của Matryoshka (`rq2_mrl_pareto_analysis.csv`, `BAAI/bge-m3`)

| Chiều `d` | Hit@10 | NDCG@10 | Bảo toàn NDCG (%) | RAM ước tính (MB) | Tiết kiệm RAM (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 64 | 0,3000 | 0,2327 | 52,73% | 24,4 | 93,8% |
| 128 | 0,4400 | 0,3284 | 74,42% | 48,8 | 87,5% |
| **256** | **0,5400** | **0,3951** | **89,52%** | **97,7** | **75,0%** |
| 512 | 0,5500 | 0,4166 | 94,41% | 195,3 | 50,0% |
| 768 | 0,5600 | 0,4299 | 97,41% | 293,0 | 25,0% |
| 1024 | 0,6000 | 0,4413 | 100,00% | 390,6 | 0,0% |

### 6.5. RQ3 & Kiểm chuẩn truy xuất độc lập trên `VLQA-test` (`N = 1.734`) và `GraphMH-test`

| Chế độ kiến trúc | VLQA Hit@10 | VLQA MRR@10 | VLQA NDCG@10 (95% CI) | VLQA Comp@10 | VLQA P95 (ms) | GraphMH NDCG@10 | GraphMH Comp@10 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sparse-only (BM25) | 0,5087 | 0,3404 | 0,3688 `[0,3490–0,3886]` | 0,4677 | 202,4 | 0,0776* | 0,0168* |
| Dense-only (MRL 256d) | 0,7180 | 0,4711 | 0,5149 `[0,4971–0,5337]` | 0,6592 | 81,4 | 0,2470* | 0,1092* |
| Hybrid (RRF) | 0,7163 | 0,4638 | 0,5075 `[0,4894–0,5266]` | 0,6580 | 262,7 | `[Đang cập nhật]` | `[Đang cập nhật]` |
| Hybrid + Reranker (Stage-2 CE) | **0,7982** | **0,5619** | **0,6020** `[0,5837–0,6197]` | **0,7376** | 621,1 | **0,3169*** | **0,1513*** |
| Hybrid + Graph (Full, `w*` trên `dev`) | `[Đang chạy sau sửa thang Sigmoid]` | `[Đang cập nhật]` | `[Đang cập nhật]` | `[Đang cập nhật]` | `[Đang cập nhật]` | `[Đang chạy trên đủ 99+100 câu]` | `[Đang cập nhật]` |

> \* Các số liệu GraphMH đánh dấu `*` là đợt đo trung gian (`N = 119` câu kiểm thử) trước khi hoàn tất đủ 100 câu nhánh `REFERENCE` và trước lượt quét `w*` trên tập `dev` sau khi khắc phục lệch thang Sigmoid ở Tầng 3. Toàn bộ cột sẽ được cập nhật ngay khi cụm GPU kết thúc.

### 6.6. Kiểm định Phương án A (`rerank_gate`: so sánh Bi-Encoder tinh chỉnh và Cross-Encoder trên cùng Top-50)

| Phương pháp xếp hạng tầng 2 | `VLQA-test` NDCG@10 | `VLQA-test` Hit@5 | `GraphMH-test` NDCG@10 | `GraphMH-test` Hit@5 |
| --- | :---: | :---: | :---: | :---: |
| Hybrid RRF (Baseline) | `[Đang chạy rerank_gate]` | `[Đang cập nhật]` | `[Đang cập nhật]` | `[Đang cập nhật]` |
| BGE-M3 Zero-shot (1024d) | `[Đang cập nhật]` | `[Đang cập nhật]` | `[Đang cập nhật]` | `[Đang cập nhật]` |
| VietLawBERT Fine-tuned (256d / 1024d) | `[Đang cập nhật]` | `[Đang cập nhật]` | `[Đang cập nhật]` | `[Đang cập nhật]` |
| Cross-Encoder (`bge-reranker-v2-m3`) | `[Đang cập nhật]` | `[Đang cập nhật]` | `[Đang cập nhật]` | `[Đang cập nhật]` |

### 6.7. RQ4 — Đánh giá chất lượng sinh câu trả lời RAG (`rq4_llm_judge_summary.csv`, `N = 50`, 0 mẫu lỗi)

| Tiêu chí chấm điểm | Điểm trung bình | Ghi chú |
| --- | :---: | --- |
| Độ trung thực với ngữ cảnh (`Faithfulness`) | **0,7844** (78,44%) | 50/50 mẫu hợp lệ |
| Mức độ bám sát câu hỏi (`Answer Relevance`) | **0,7074** (70,74%) | 50/50 mẫu hợp lệ |
| Độ chính xác ngữ cảnh truy xuất (`Context Precision`) | **0,5426** (54,26%) | 50/50 mẫu hợp lệ |

---

## 7. Cấu trúc thư mục

```text
vietlawbert/
├── src/
│   ├── configs/            # Cấu hình .env, đường dẫn đa HĐH, định danh toàn cục (global_id)
│   ├── crawler/            # Pha 1: Scrapy spider, chạy phân mảnh, tải phụ lục, OCR
│   ├── preprocess/         # Pha 2a: AST parser 7 tầng, làm sạch văn bản, HTML/PDF/DOCX
│   ├── quality/            # Pha 2b: Kiểm toán kho dữ liệu, 3 cổng chất lượng, kiểm tra CSDL
│   ├── pipeline/           # Pha 2c: Đưa dữ liệu vào MongoDB / Qdrant / Elasticsearch
│   ├── artifacts/          # Quản lý vết dữ liệu chuẩn hóa và hợp nhất lô
│   ├── database/           # Pha 3: Dựng đồ thị Neo4j HIN và client cho 4 kho
│   ├── training/           # Pha 4: Nhúng đồ thị 128d, khai phá bộ ba HIN, huấn luyện MRL
│   ├── rag/                # Pha 5a: Truy xuất lai 4 tầng, tìm kiếm ES, tầng sinh đa LLM
│   ├── benchmark/          # Pha 5b: Bộ đánh giá RQ1–RQ4, rerank_gate, multi-hop, thống kê
│   ├── mcp_servers/        # Các máy chủ MCP cho agent pháp lý
│   ├── demo/               # Giao diện web Gradio (UI + tầng dịch vụ)
│   └── cli/                # Tập lệnh con điều khiển từng công đoạn
├── tests/                  # Kiểm thử tự động (unit / system / model / evaluation)
├── scripts/                # Tự động hóa chạy thực nghiệm và triển khai Cloud GPU
├── docs/                   # Đề cương, tài liệu kiến trúc, tổng hợp nguồn tham khảo và Q&A phản biện
├── outputs/                # Kết quả thực nghiệm, mô hình, nhật ký (không commit tệp nặng)
├── main.py                 # Điểm vào CLI chính theo từng pha
├── docker-compose.yml      # Cụm 5 container: Qdrant, Elasticsearch, Neo4j, MongoDB, Redis
├── pyproject.toml          # Cấu hình gói Python và pytest
└── requirements.txt        # Danh sách thư viện phụ thuộc
```

---

## 8. Nguồn dữ liệu và trích dẫn học thuật

- **Kho Văn bản Quy phạm Pháp luật Việt Nam:** Dữ liệu mở của cơ quan nhà nước theo Nghị định 47/2020/NĐ-CP, thu thập phục vụ nghiên cứu học thuật phi thương mại từ Cổng thông tin điện tử pháp luật Quốc gia (`vbpl.vn`).
- **Bộ kiểm chuẩn VLQA:** Sử dụng độc lập cho pha đánh giá ngoài (không dùng trong huấn luyện), trích dẫn công trình công bố của Nguyen et al. (2025), *VLQA: A Large-Scale Vietnamese Legal Question Answering Benchmark* (`arXiv:2507.19995`).
- **Công trình tiền nhiệm:** Chau et al. (2020), *VNLawBERT: A Vietnamese Legal Answer Selection Approach Using BERT Language Model*, Hội nghị NICS 2020.
