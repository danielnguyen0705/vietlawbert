/**
 * Phân hệ Hỏi đáp Pháp lý (RAG): gửi truy vấn tới `/api/chat`, hiển thị câu trả lời,
 * danh sách điều khoản dẫn chứng, cảnh báo hiệu lực thời gian và phản hồi người dùng.
 */

import { sendChatQuery, sendFeedback } from "./api.js";

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function initChatView(health) {
  const modeSel = document.getElementById("chat-mode");
  const topkInput = document.getElementById("chat-topk");
  const topkVal = document.getElementById("chat-topk-val");
  const form = document.getElementById("chat-form");
  const textarea = document.getElementById("chat-input");
  const submitBtn = document.getElementById("chat-submit");
  const historyBox = document.getElementById("chat-history");
  const evidenceBox = document.getElementById("evidence-list");
  const metricsBox = document.getElementById("chat-metrics");

  const modes = health.retrieval_modes || ["Full (+ Graph Rerank)", "Hybrid-RRF", "Dense", "Sparse (BM25)"];
  modeSel.innerHTML = modes
    .map((m) => `<option value="${escapeHtml(m)}"${m === health.default_mode ? " selected" : ""}>${escapeHtml(m)}</option>`)
    .join("");

  topkInput.value = String(health.default_top_k || 5);
  topkVal.textContent = topkInput.value;
  topkInput.addEventListener("input", () => {
    topkVal.textContent = topkInput.value;
  });

  document.querySelectorAll(".sample-q").forEach((btn) => {
    btn.addEventListener("click", () => {
      textarea.value = btn.textContent.trim();
      textarea.focus();
    });
  });

  textarea.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      form.requestSubmit();
    }
  });

  function renderMetrics(res) {
    metricsBox.innerHTML = `
      <div class="metric-row"><span>Truy xuất</span><strong>${Number(res.retrieval_ms || 0).toFixed(1)} ms</strong></div>
      <div class="metric-row"><span>Tạo sinh</span><strong>${Number(res.generation_ms || 0).toFixed(1)} ms</strong></div>
      <div class="metric-row"><span>Attribution</span><strong>${(Number(res.attribution_score || 0) * 100).toFixed(1)}%</strong></div>
      <div class="metric-row"><span>Mô hình sinh</span><strong>${escapeHtml(res.model_used || "—")}</strong></div>
    `;
  }

  function renderEvidence(docs) {
    if (!docs || !docs.length) {
      evidenceBox.className = "evidence-list inspector-empty";
      evidenceBox.textContent = "Không tìm thấy điều khoản dẫn chứng phù hợp.";
      return;
    }
    evidenceBox.className = "evidence-list";
    evidenceBox.innerHTML = docs
      .map((d, idx) => {
        const score = d.final_rerank_score ?? d.rrf_score ?? 0;
        const warn = d.temporal_warning
          ? `<div class="evidence-warn">Cảnh báo hiệu lực: ${escapeHtml(d.temporal_warning)}</div>`
          : "";
        return `
          <article class="evidence-card">
            <div class="evidence-head">
              <span>[${idx + 1}] ${escapeHtml(d.doc_number || "Không rõ số hiệu")}</span>
              <span>${Number(score).toFixed(4)}</span>
            </div>
            <div class="evidence-path">${escapeHtml(d.hierarchy_path || d.chunk_id || "")}</div>
            ${warn}
            <div class="evidence-body">${escapeHtml(d.content || d.text || "")}</div>
          </article>
        `;
      })
      .join("");
  }

  function appendMessage(role, content, meta = "", feedbackPayload = null) {
    const empty = historyBox.querySelector(".chat-empty");
    if (empty) empty.remove();

    const el = document.createElement("div");
    el.className = `msg ${role === "user" ? "msg-user" : "msg-bot"}`;
    const metaHtml = meta ? `<div class="msg-meta">${escapeHtml(meta)}</div>` : "";
    el.innerHTML = `${metaHtml}<div>${escapeHtml(content)}</div>`;

    if (feedbackPayload) {
      const bar = document.createElement("div");
      bar.className = "feedback-bar";
      ["Chính xác", "Thiếu căn cứ", "Sai hiệu lực"].forEach((label) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "btn";
        b.textContent = label;
        b.addEventListener("click", async () => {
          b.disabled = true;
          try {
            await sendFeedback({ ...feedbackPayload, rating: label });
            b.textContent = `${label} (Đã lưu)`;
          } catch {
            b.disabled = false;
          }
        });
        bar.appendChild(b);
      });
      el.appendChild(bar);
    }

    historyBox.appendChild(el);
    historyBox.scrollTop = historyBox.scrollHeight;
  }

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const query = textarea.value.trim();
    if (!query) return;

    const mode = modeSel.value;
    const top_k = Number(topkInput.value || 5);
    textarea.value = "";
    submitBtn.disabled = true;
    appendMessage("user", query, `Chế độ: ${mode} | Top-${top_k}`);

    try {
      const res = await sendChatQuery({ query, mode, top_k });
      const tag = res.mock ? "MOCK" : "REAL RAG";
      appendMessage(
        "bot",
        res.answer || "Không có nội dung phản hồi.",
        `VietLawBERT (${tag}) | ${res.model_used || "—"} | Truy xuất ${Number(res.retrieval_ms || 0).toFixed(0)} ms`,
        { query, answer: res.answer || "", mode }
      );
      renderMetrics(res);
      renderEvidence(res.docs || []);
    } catch (err) {
      appendMessage("bot", `Lỗi truy vấn: ${err.message}`, "Hệ thống");
    } finally {
      submitBtn.disabled = false;
      textarea.focus();
    }
  });
}
