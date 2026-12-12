# AGENTS.md — Dự án VietLawBERT (Antigravity Bridge)

Tệp này là bản rút gọn nạp tự động cho Antigravity trong thư mục `vietlawbert/`. Bản đầy đủ (33 KB) nằm tại [CLAUDE.md](./CLAUDE.md); đọc thêm các phần tương ứng trong `CLAUDE.md` khi làm báo cáo, slide, VLQA, hoặc thiết kế sâu.

**Thứ tự ưu tiên khi mâu thuẫn:** (1) Chỉ đạo của thầy hướng dẫn → (2) Ràng buộc VLQA (`VLQA-Data-memorandum-Vi-2027.pdf`) → (3) Đề cương Khóa luận v3.1 → (4) `CLAUDE.md` và các skill chung.

## 1. Bộ nhớ chung của dự án (Bắt buộc đọc & cập nhật)
- Chỉ mục memory: `/home/dell/.claude/projects/-home-dell-Desktop/memory/MEMORY.md`
- Trước khi chỉnh mã, chạy thực nghiệm hoặc chốt phương án, đọc `MEMORY.md` và tệp memory chủ đề liên quan (nhất là phiên gần nhất `vietlawbert-collision-and-ab-2026-12-10.md`).
- Sau khi hoàn thành mốc mới, phát hiện lỗi, chạy thực nghiệm hoặc đổi trạng thái: cập nhật trực tiếp tệp trong `/home/dell/.claude/projects/-home-dell-Desktop/memory/` và đồng bộ `MEMORY.md`.

## 2. Quy tắc giao tiếp (Bắt buộc)
- Trả lời bằng tiếng Việt khoa học chuẩn; áp dụng `natural-human-writing` cho mọi văn bản đọc.
- **Kết luận trước, một ý một dòng.** Không mở đầu bằng lời chào, lời khen hay nhắc lại câu hỏi.
- Câu hỏi đơn ≤ 5 câu; giao việc báo kết quả ≤ 5 dòng + tên tệp + rủi ro (nếu có) + tối đa 1 bước tiếp theo.
- Không bịa số, không đoán tên trường/tệp; không thấy thì nói "không thấy" kèm cách kiểm tra.
- Mọi nhận định có số liệu phải ghi nguồn (tệp, ngày chạy, mục Đề cương hoặc tài liệu tham khảo).

## 3. Quy ước làm việc bắt buộc
- Người dùng là **Đạt** (cùng nhóm với **Cường**).
- **Đạt tự commit git.** Agent chỉ tạo/sửa tệp; **không** chạy `git commit`, **không** `git push`.
- **Không lưu, in hay rò rỉ bí mật** (`.env`, mật khẩu, token). Đọc cấu hình qua `configs.config`.
- **Viết mã đi kèm kiểm thử;** kiểm thử chỉ dùng **dữ liệu tổng hợp**, tuyệt đối không nhúng nội dung thật hay dữ liệu VLQA.
- **Chuẩn docstring & chú thích (bắt buộc cho mọi tệp `.py` tạo mới hoặc sửa):**
  - Mọi tệp `.py` phải có docstring đầu tệp viết bằng tiếng Việt tự nhiên (theo `/natural-human-writing`), nêu rõ: mục đích module, vai trò trong kiến trúc, đầu vào/đầu ra chính và cơ chế dự phòng/biên lỗi.
  - Các hàm/lớp và nhánh xử lý quan trọng phải có chú thích ngắn gọn giải thích *vì sao* làm như vậy, để người đọc mới hiểu ngay mà không phải đoán.
- **Tương thích đa nền tảng & sạch cấu trúc repo:**
  - Mọi đường dẫn phải dùng `pathlib.Path` neo theo `configs.paths.ROOT_DIR` hoặc biến môi trường `.env` — tuyệt đối không viết cứng đường dẫn cục bộ (`/home/...`, `/mnt/...`, `C:\...`) hay bí mật trong mã nguồn/script.
  - Giữ cây thư mục gọn, đúng tầng (`src/`, `scripts/`, `tests/`, `outputs/`), không xả tệp log/flag tạm vào thư mục gốc.
- Tác vụ chỉ đọc tuyệt đối không ghi lên MongoDB/Neo4j/Qdrant/Elasticsearch và không xóa dữ liệu/cache JSONL/quarantine.
- Dùng mặc định `ponytail` (thay đổi nhỏ nhất giải quyết trọn vẹn) trừ khi Đạt yêu cầu mở rộng.

## 4. Ưu tiên công việc (Chỉ đạo của thầy)
1. Hoàn thiện và rà soát dữ liệu (độ sạch, cấu trúc phân cấp, ID liên kho, quy mô theo `count(DISTINCT doc_number)`).
2. Thực nghiệm và phân tích sớm (RQ1–RQ4, ablation, kiểm định thống kê, đối soát baseline VNLawBERT).
3. Slide, deploy, cloud app làm sau (không bắt buộc; trong báo cáo đặt ở hướng phát triển). Nếu Đạt đề xuất mục 3 khi mục 1–2 chưa xong, nhắc 1 dòng rồi làm theo yêu cầu.

## 5. Bố cục báo cáo 6 phần & Từ ngữ chuẩn (xem chi tiết Phần 5–7 trong `CLAUDE.md`)
- Bố cục cố định: **I. Mở đầu → II. Cơ sở lý thuyết & nghiên cứu liên quan → III. Dữ liệu → IV. Phương pháp → V. Thực nghiệm & phân tích → VI. Kết luận & hướng phát triển**.
- Trạng thái mục: ghi rõ `Hoàn thành` (kèm số đo/nguồn) / `Đang chạy` / `Chưa chạy` (khung giữ chỗ).
- Từ ngữ cấm trong báo cáo/slide: không dùng "cứu/vá", "chốt", "đào lại/re-mine", "nạp", "xịn/ổn/tạm được", "chắc là/có vẻ" → thay bằng "phân loại lại đúng/khắc phục", "xác nhận/thống nhất", "khai phá lại", "đưa vào kho (ingest)", số đo cụ thể, "chưa xác minh" kèm cách kiểm tra.

## 6. Skill điều phối theo từng khâu VietLawBERT
- **Mặc định xuyên suốt:** `ponytail` (code), `natural-human-writing` (văn xuôi/báo cáo/slide), `research` + `deep-research` + `tavily-research` (504 phân hệ nghiên cứu, đọc bài báo, kiểm toán số liệu, phản biện và viết khóa luận), `notebooklm` (kết nối notebook `VietLawBERT` khi Đạt yêu cầu).
- **Codebase / kiến trúc:** `graphify` (ưu tiên `graphify-out/` nếu đã có).
- **Văn bản phi chuẩn / PDF OCR:** `extract-document-data` (chỉ trả offset/nhãn, không viết lại luật), `pdf-conversion-router`.
- **Backbone / MRL / RAG / Training / Cloud GPU:** `embedding-strategies`, `rag-implementation`, `ml-engineer`, `remote-gpu-trainer` (nhớ xóa VLQA tạm bằng `VLQA_WIPE=1` khi dùng cloud).
- **Slide / Báo cáo / Bảng biểu:** `pptx`, `docx`, `xlsx`, `pdf`.
