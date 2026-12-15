# Hướng dẫn Chấm mù Hiệu chuẩn Hệ thống Hỏi đáp Pháp lý VietLawBERT

Mỗi phiếu gồm **30 câu hỏi** (trộn ngẫu nhiên thứ tự). Với mỗi câu, đọc kỹ **Câu hỏi (`Query`)**, **5 đoạn Ngữ cảnh truy xuất (`Retrieved_Contexts`, gồm cả cảnh báo hiệu lực Neo4j nếu có)** và **Câu trả lời của hệ thống (`Generated_Answer`)**, rồi điền đúng thang **3 mức: `0`, `0.5`, hoặc `1`** vào 3 cột điểm:

| Cột cần điền | `1` (Đạt hoàn toàn) | `0.5` (Đạt một phần) | `0` (Không đạt) |
| --- | --- | --- | --- |
| **`Human_Faithfulness`** | Mọi luận điểm và cảnh báo hiệu lực bám sát hoàn toàn ngữ cảnh cung cấp, không bịa điều luật, không đọc nhầm ngày hiệu lực. | Phần lõi bám sát ngữ cảnh nhưng có 1 chi tiết suy diễn ngoài tài liệu hoặc ghi nhầm nhẹ siêu dữ liệu. | Bịa điều luật/số hiệu không có trong ngữ cảnh hoặc mâu thuẫn trực tiếp với nội dung trích dẫn. |
| **`Human_Relevance`** | Trả lời trực tiếp, đầy đủ và cô đọng đúng trọng tâm câu hỏi người dùng. | Trả lời được một phần trọng tâm, còn thiếu ý hoặc trình bày lan man sang văn bản ít liên quan. | Lạc đề hoàn toàn, hoặc từ chối trả lời dù ngữ cảnh có đủ thông tin. |
| **`Human_Precision`** | Đa số ngữ cảnh (từ 4/5 đoạn trở lên) liên quan trực tiếp và hữu ích để trả lời câu hỏi. | Khoảng 2–3/5 đoạn hữu ích, còn lại nhiễu hoặc cắt cụt. | 0–1/5 đoạn hữu ích (ngữ cảnh gần như lạc đề hoàn toàn). |

### Cột tùy chọn
- **`Human_Error_Tags`**: Ghi `NONE` nếu không lỗi, hoặc ghi mã lỗi (phân cách bởi `;`): `E1` Sai cấp TW/ĐP | `E2` Sai mức phạt | `E3` Sai điều/khoản | `E4` Sai phiên bản/sửa đổi | `E5` Lệch lĩnh vực | `E6` Sai loại VB | `E7` Sai ngày/hiệu lực | `E8` Sai loại yêu cầu | `E9` Cắt cụt/thiếu ý | `E10` Không truy hồi được.
- **`Human_Note`**: Ghi chú ngắn 1 câu nếu gặp ca đặc biệt.

> **Nguyên tắc chấm mù:** Chấm độc lập, không trao đổi điểm với cộng tác viên khác trước khi nộp phiếu.
