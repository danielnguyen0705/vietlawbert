/**
 * Google Apps Script nhận kết quả đánh giá từ trang web và ghi thẳng vào Google Sheet.
 *
 * Hướng dẫn gắn vào Google Sheet (làm đúng 1 lần):
 * 1. Tạo 1 Google Sheet mới (ví dụ: "Minh chứng đánh giá câu trả lời pháp lý").
 * 2. Chọn Tiện ích mở rộng (Extensions) -> Apps Script.
 * 3. Xóa mã mặc định, dán toàn bộ nội dung tệp này vào rồi nhấn Lưu.
 * 4. Nhấn Triển khai (Deploy) -> Tùy chọn triển khai mới (New deployment) -> Ứng dụng web (Web app):
 *    - Thực thi với tư cách: Tôi (Me)
 *    - Người có quyền truy cập: Bất kỳ ai (Anyone)
 * 5. Sao chép đường dẫn Ứng dụng web (dạng https://script.google.com/macros/s/.../exec)
 *    để truyền vào `--webhook-url` khi xuất gói web tĩnh.
 */

var SHEET_NAME = "KetQuaChamTay";
var HEADERS = [
  "ThoiGianLuu",
  "MaNguoiCham",
  "NhanNguoiCham",
  "Sample_ID",
  "Human_Faithfulness",
  "Human_Relevance",
  "Human_Precision",
  "Human_Error_Tags",
  "Human_Note"
];

function getOrCreateSheet_() {
  var ss = SpreadsheetApp.getActiveSpreadsheet();
  var sheet = ss.getSheetByName(SHEET_NAME);
  if (!sheet) {
    sheet = ss.insertSheet(SHEET_NAME);
  }
  if (sheet.getLastRow() === 0) {
    sheet.appendRow(HEADERS);
    sheet.setFrozenRows(1);
  }
  return sheet;
}

function doPost(e) {
  var lock = LockService.getScriptLock();
  lock.waitLock(15000);
  try {
    var payload = JSON.parse((e && e.postData && e.postData.contents) ? e.postData.contents : "{}");
    var code = String(payload.code || "").trim().toUpperCase();
    var reviewerLabel = String(payload.reviewer_label || "").trim();
    var rows = Array.isArray(payload.rows) ? payload.rows : [];
    var nowStr = Utilities.formatDate(new Date(), "Asia/Ho_Chi_Minh", "yyyy-MM-dd HH:mm:ss");

    if (!code || rows.length === 0) {
      return ContentService.createTextOutput(JSON.stringify({ ok: false, error: "Thiếu mã hoặc dữ liệu." }))
        .setMimeType(ContentService.MimeType.JSON);
    }

    var sheet = getOrCreateSheet_();
    var existing = sheet.getDataRange().getValues();
    var keyToRowIndex = {};
    for (var i = 1; i < existing.length; i++) {
      var k = String(existing[i][1] || "").trim().toUpperCase() + "::" + String(existing[i][3] || "").trim();
      keyToRowIndex[k] = i + 1; // 1-based row index
    }

    var toAppend = [];
    for (var j = 0; j < rows.length; j++) {
      var r = rows[j] || {};
      var sid = String(r.sample_id || "").trim();
      if (!sid) continue;

      var rowValues = [
        nowStr,
        code,
        reviewerLabel,
        sid,
        String(r.human_faithfulness || ""),
        String(r.human_relevance || ""),
        String(r.human_precision || ""),
        String(r.human_error_tags || ""),
        String(r.human_note || "")
      ];
      var key = code + "::" + sid;
      if (keyToRowIndex[key]) {
        sheet.getRange(keyToRowIndex[key], 1, 1, HEADERS.length).setValues([rowValues]);
      } else {
        toAppend.push(rowValues);
        keyToRowIndex[key] = existing.length + toAppend.length;
      }
    }

    if (toAppend.length > 0) {
      sheet.getRange(sheet.getLastRow() + 1, 1, toAppend.length, HEADERS.length).setValues(toAppend);
    }

    return ContentService.createTextOutput(JSON.stringify({ ok: true, saved: rows.length }))
      .setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService.createTextOutput(JSON.stringify({ ok: false, error: String(err) }))
      .setMimeType(ContentService.MimeType.JSON);
  } finally {
    lock.releaseLock();
  }
}
