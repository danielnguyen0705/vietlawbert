# VietLawBERT

Hệ thống truy xuất và hỏi đáp Văn bản Quy phạm Pháp luật Việt Nam kết hợp biểu diễn **Hierarchy-Aware Matryoshka (`BAAI/bge-m3`)** và **Đồ thị Tri thức Dị thể (HIN)** trên 4 cơ sở dữ liệu lai.

---

## 1. Tổng quan kiến trúc

```text
Thu thập (vbpl.vn) -> AST Parser 7 tầng + Làm sạch -> 4 Kho dữ liệu (MongoDB / Qdrant / ES / Neo4j)
                                                            |
Huấn luyện VietLawBERT-MRL (HIN Hard Negatives + SupCon) <--+
          |
          v
Truy xuất lai 4 tầng (Hybrid RRF -> Cross-Encoder -> Grounded-Bridge CE -> Toán tử Thời gian)
          |
          v
Giao diện Web 2D/3D + RAG (`src/demo/app.py`) & MCP Servers (`src/mcp_servers/`)
```

### Bản đồ các gói mã nguồn (`src/`)

| Gói | Vai trò chính |
| --- | --- |
| `src/configs/` | Tải `.env`, quản lý đường dẫn đa hệ điều hành (`paths.py`), chuẩn hóa định danh văn bản (`global_id.py`) |
| `src/crawler/` | Thu thập phân mảnh `vbpl.vn`, tải phụ lục và OCR cục bộ (Tesseract) |
| `src/preprocess/` | Chuyển đổi HTML/PDF/DOCX, khôi phục bảng mã cũ (TCVN3/VNI) và phân tích cây AST 7 tầng |
| `src/quality/` | Kiểm toán chất lượng ngữ liệu 3 cổng và kiểm tra tính đồng bộ của 4 CSDL |
| `src/pipeline/` & `src/artifacts/` | Đưa dữ liệu vào MongoDB, Qdrant, Elasticsearch và hợp nhất các lô thu thập |
| `src/database/` | Dựng đồ thị Neo4j HIN (22 quan hệ pháp lý) và cung cấp client cho 4 kho dữ liệu |
| `src/training/` | Tính nhúng đồ thị 128d, khai phá bộ ba đối lập HIN và huấn luyện mô hình MRL |
| `src/rag/` | Động cơ truy xuất 4 tầng (`retriever.py`, `es_retriever.py`) và tầng tạo sinh đa LLM (`generator.py`) |
| `src/benchmark/` | Đánh giá tự động trên VLQA, bộ đa bước HIN, kiểm định thống kê và LLM-as-Judge |
| `src/demo/` | Ứng dụng Web tách bạch (`web/` HTML/CSS/JS + `server/` Python REST API) gồm Hỏi đáp RAG & Đồ thị 2D/3D |
| `src/mcp_servers/` & `src/cli/` | Giao thức MCP cho AI Agents và tập lệnh dòng lệnh theo từng pha |

---

## 2. Cài đặt nhanh (Linux / macOS / Windows)

Yêu cầu: Python 3.11–3.12 và Docker.

**Linux / macOS:**
```bash
git clone <repo-url> vietlawbert && cd vietlawbert
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
git clone <repo-url> vietlawbert; cd vietlawbert
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m playwright install chromium
Copy-Item .env.example .env
```

Khởi chạy cụm cơ sở dữ liệu (MongoDB `db`, Qdrant, Elasticsearch, Neo4j, Redis):
```bash
docker compose up -d qdrant elasticsearch neo4j db redis
python main.py --phase check
```

Các biến chính trong `.env` (tệp đã được `.gitignore`): kết nối 4 CSDL (`NEO4J_*`, `QDRANT_*`, `ES_*`, `MONGO_*`), đường dẫn dữ liệu (`DATA_STORAGE_ROOT`, `VLQA_DIR`), cấu hình thiết bị (`EMBED_DEVICE`, `BASE_MODEL_NAME`, `HF_TOKEN`) và khóa API LLM (`PRIMARY_LLM_*`, `EVAL_API_*`).

---

## 3. Sử dụng

### Chạy giao diện Web (Đồ thị HIN 2D/3D & Hỏi đáp Pháp lý)
```bash
python src/demo/app.py --port 8505                  # Chế độ giao diện thử nghiệm + Đồ thị thật (không cần Docker)
python src/demo/app.py --port 8505 --real-backend   # Kết nối trực tiếp 4 CSDL & LLM thật
```
Mở trình duyệt tại `http://127.0.0.1:8505`.

### Chạy theo pha hoặc trọn bộ thực nghiệm trên GPU
```bash
python main.py --phase crawl        # Thu thập VBQPPL
python main.py --phase ingest       # Tiền xử lý AST và nạp 4 kho
python main.py --phase graph        # Dựng đồ thị HIN trên Neo4j
python main.py --phase train        # Huấn luyện VietLawBERT-MRL
python main.py --phase benchmark    # Đánh giá truy xuất và tạo sinh
python main.py --ask "Vượt đèn đỏ xe máy phạt bao nhiêu?" --top-k 5

# Chạy một mạch toàn bộ thực nghiệm trên máy chủ GPU
BUILD_DATA=0 bash scripts/run_all_experiments.sh cuda
```

### Kiểm thử tự động
```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q tests/unit tests/system/test/retrieval_ir tests/system/test/global_id
```

---

## 4. Tóm tắt quy mô và kết quả chính

Chi tiết thiết kế thực nghiệm, kiểm định thống kê và phân tích lỗi được trình bày đầy đủ trong Khóa luận Tốt nghiệp và các tệp CSV tại `outputs/benchmark/results/` (biểu đồ tại `img/`).

- **Kho dữ liệu (4 CSDL đồng bộ):** `154.241` văn bản sạch (MongoDB), `6.737.312` phân đoạn/vector (Qdrant & Elasticsearch), `159.150` nút văn bản và `1.223.769` cạnh quan hệ pháp lý trên Neo4j.
- **Biểu diễn VietLawBERT-MRL (`BAAI/bge-m3`):** Lát cắt triển khai `d = 256` bảo toàn `89,52%` NDCG@10 trong khi giảm `75%` dung lượng RAM (`P95 = 81,4 ms`); phiên bản `1024d` đạt `NDCG@10 = 0,4933 – 0,5039` trên `vietlawbench_vlqa` (vượt `BGE-M3 Zero-shot 0,4669`, `E5-large Zero-shot 0,4843` và `BM25 0,3841`).
- **Truy xuất 4 tầng & Tạo sinh có căn cứ:** Trên `VLQA-test` độc lập (`N = 1.734`, `0%` rò rỉ), `Hybrid + Cross-Encoder` đạt `NDCG@10 = 0,6020` / `Hit@10 = 79,82%`, còn `Hybrid + Graph (Full, w* = 2.0)` nâng độ phủ đỉnh lên `Hit@10 = 80,57%` và `Completeness@10 = 75,37%` (`p = 6,17e-04`, so với `BM25 46,77%`). Trên `GraphMH-test` (`N = 146`), nhánh đồ thị dẫn đầu `Hit@10 = 56,16%` và tăng `Completeness@10` nhánh thay thế thời gian thêm `+71,5%` tương đối (`0,0946 → 0,1622`). Độ trung thực tạo sinh (`Faithfulness`) đạt `78,44%` trên `50/50` mẫu hợp lệ.

---

## 5. Nguồn dữ liệu và trích dẫn

- **VBQPPL Việt Nam:** Dữ liệu mở của cơ quan nhà nước (Nghị định 47/2020/NĐ-CP), thu thập từ `vbpl.vn` phục vụ nghiên cứu học thuật phi thương mại.
- **VLQA Benchmark:** Nguyen et al. (2025), *VLQA: A Large-Scale Vietnamese Legal Question Answering Benchmark* (`arXiv:2507.19995`), sử dụng độc lập cho đánh giá ngoài.
- **Công trình tiền nhiệm:** Chau et al. (2020), *VNLawBERT: A Vietnamese Legal Answer Selection Approach Using BERT Language Model* (NICS 2020).
