(function () {
  "use strict";

  const ERROR_LABELS = {
    NONE: "Không có sai sót đáng kể",
    E1: "Lỗi 1 (Nhầm cấp ban hành trung ương hoặc địa phương)",
    E2: "Lỗi 2 (Nhầm chế tài hoặc mức xử phạt)",
    E3: "Lỗi 3 (Nhầm số điều hoặc khoản cụ thể)",
    E4: "Lỗi 4 (Nhầm phiên bản văn bản gốc, văn bản sửa đổi hoặc văn bản hợp nhất)",
    E5: "Lỗi 5 (Lạc lĩnh vực do trùng từ khóa)",
    E6: "Lỗi 6 (Nhầm loại văn bản quy phạm pháp luật)",
    E7: "Lỗi 7 (Nhầm mốc hiệu lực hoặc hiểu nhầm ngày bắt đầu hiệu lực thành ngày hết hiệu lực)",
    E8: "Lỗi 8 (Hiểu sai yêu cầu của người hỏi)",
    E9: "Lỗi 9 (Trình bày thiếu chi tiết hoặc nội dung bị cắt cụt)",
    E10: "Lỗi 10 (Không tìm thấy căn cứ pháp lý liên quan)"
  };

  const state = {
    mode: "server",
    webhookUrl: "",
    code: "",
    reviewerLabel: "",
    items: [],
    currentIndex: 0,
    filter: "all",
    draft: {
      human_faithfulness: "",
      human_relevance: "",
      human_precision: "",
      human_error_tags: [],
      human_note: ""
    }
  };

  const els = {
    loginView: document.getElementById("loginView"),
    appView: document.getElementById("appView"),
    loginForm: document.getElementById("loginForm"),
    codeInput: document.getElementById("codeInput"),
    loginError: document.getElementById("loginError"),
    loginBtn: document.getElementById("loginBtn"),
    reviewerLabel: document.getElementById("reviewerLabel"),
    progressText: document.getElementById("progressText"),
    progressFill: document.getElementById("progressFill"),
    guideBtn: document.getElementById("guideBtn"),
    submitAllBtn: document.getElementById("submitAllBtn"),
    logoutBtn: document.getElementById("logoutBtn"),
    questionPills: document.getElementById("questionPills"),
    prevBtn: document.getElementById("prevBtn"),
    nextBtn: document.getElementById("nextBtn"),
    metaOrder: document.getElementById("metaOrder"),
    metaDone: document.getElementById("metaDone"),
    queryText: document.getElementById("queryText"),
    contextCount: document.getElementById("contextCount"),
    toggleAllCtxBtn: document.getElementById("toggleAllCtxBtn"),
    contextList: document.getElementById("contextList"),
    answerText: document.getElementById("answerText"),
    saveStatus: document.getElementById("saveStatus"),
    faithSelect: document.getElementById("faithSelect"),
    relSelect: document.getElementById("relSelect"),
    precSelect: document.getElementById("precSelect"),
    errorSelect: document.getElementById("errorSelect"),
    selectedErrors: document.getElementById("selectedErrors"),
    noteInput: document.getElementById("noteInput"),
    saveBtn: document.getElementById("saveBtn"),
    saveNextBtn: document.getElementById("saveNextBtn"),
    guideModal: document.getElementById("guideModal"),
    guideBackdrop: document.getElementById("guideBackdrop"),
    closeGuideBtn: document.getElementById("closeGuideBtn"),
    submitModal: document.getElementById("submitModal"),
    submitBackdrop: document.getElementById("submitBackdrop"),
    closeSubmitBtn: document.getElementById("closeSubmitBtn"),
    submitSummaryText: document.getElementById("submitSummaryText"),
    submitResultText: document.getElementById("submitResultText"),
    confirmSubmitBtn: document.getElementById("confirmSubmitBtn")
  };

  function storageKey(code) {
    return "luat_eval_grades_v1_" + code.toUpperCase();
  }

  function loadLocalCache(code) {
    try {
      const raw = localStorage.getItem(storageKey(code));
      return raw ? JSON.parse(raw) : {};
    } catch (_) {
      return {};
    }
  }

  function saveLocalCache(code, item) {
    try {
      const cache = loadLocalCache(code);
      cache[String(item.sample_id)] = {
        human_faithfulness: item.human_faithfulness,
        human_relevance: item.human_relevance,
        human_precision: item.human_precision,
        human_error_tags: item.human_error_tags,
        human_note: item.human_note
      };
      localStorage.setItem(storageKey(code), JSON.stringify(cache));
    } catch (_) {}
  }

  async function sha256Prefix(text) {
    const buf = new TextEncoder().encode(text.trim().toUpperCase());
    const digest = await crypto.subtle.digest("SHA-256", buf);
    const hex = Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
    return hex.slice(0, 24);
  }

  function isItemComplete(it) {
    return Boolean(it.human_faithfulness && it.human_relevance && it.human_precision);
  }

  function setStatus(text, kind) {
    els.saveStatus.textContent = text;
    els.saveStatus.className = "save-status" + (kind ? " " + kind : "");
  }

  function showLoginError(msg) {
    els.loginError.textContent = msg;
    els.loginError.classList.remove("hidden");
  }

  async function detectRuntimeConfig() {
    try {
      const res = await fetch("./api/config", { cache: "no-store" });
      if (res.ok) {
        const cfg = await res.json();
        state.mode = cfg.mode || "server";
        state.webhookUrl = cfg.webhook_url || "";
        return;
      }
    } catch (_) {}

    try {
      const res = await fetch("./config.json", { cache: "no-store" });
      if (res.ok) {
        const cfg = await res.json();
        state.mode = "static";
        state.webhookUrl = cfg.webhook_url || "";
        return;
      }
    } catch (_) {}

    state.mode = "static";
  }

  async function loadSessionByCode(rawCode) {
    const code = String(rawCode || "").trim().toUpperCase();
    if (!code) {
      throw new Error("Vui lòng nhập mã truy cập được cấp.");
    }

    let data;
    if (state.mode === "server") {
      const res = await fetch(`./api/session?code=${encodeURIComponent(code)}`, { cache: "no-store" });
      const body = await res.json();
      if (!res.ok) {
        throw new Error(body.error || "Mã truy cập không đúng.");
      }
      data = body;
    } else {
      const hash = await sha256Prefix(code);
      const res = await fetch(`./data/${hash}.json`, { cache: "no-store" });
      if (!res.ok) {
        throw new Error("Mã truy cập không đúng. Vui lòng kiểm tra lại mã bạn được gửi.");
      }
      data = await res.json();
      const cache = loadLocalCache(code);
      (data.items || []).forEach((it) => {
        const saved = cache[String(it.sample_id)];
        if (saved) {
          it.human_faithfulness = saved.human_faithfulness || "";
          it.human_relevance = saved.human_relevance || "";
          it.human_precision = saved.human_precision || "";
          it.human_error_tags = Array.isArray(saved.human_error_tags) ? saved.human_error_tags : [];
          it.human_note = saved.human_note || "";
          it.completed = isItemComplete(it);
        }
      });
    }

    state.code = code;
    state.reviewerLabel = data.reviewer_label || "Người đánh giá";
    state.items = data.items || [];

    els.reviewerLabel.textContent = state.reviewerLabel;
    els.loginView.classList.add("hidden");
    els.appView.classList.remove("hidden");

    const url = new URL(window.location.href);
    url.searchParams.set("ma", code);
    window.history.replaceState({}, "", url.toString());

    updateProgress();
    const firstPending = state.items.findIndex((it) => !isItemComplete(it));
    selectItem(firstPending >= 0 ? firstPending : 0);
  }

  function updateProgress() {
    const total = state.items.length;
    const completed = state.items.filter(isItemComplete).length;
    const pct = total > 0 ? Math.round((completed / total) * 100) : 0;
    els.progressText.textContent = `Đã chấm ${completed} / ${total} câu (${pct}%)`;
    els.progressFill.style.width = `${pct}%`;
  }

  function visibleIndices() {
    const out = [];
    state.items.forEach((it, idx) => {
      if (state.filter === "pending" && isItemComplete(it)) return;
      out.push(idx);
    });
    return out;
  }

  function renderPills() {
    els.questionPills.innerHTML = "";
    visibleIndices().forEach((idx) => {
      const it = state.items[idx];
      const done = isItemComplete(it);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pill" + (done ? " done" : "") + (idx === state.currentIndex ? " active" : "");
      btn.textContent = String(it.order);
      btn.title = `Câu ${it.order}` + (done ? " (Đã chấm xong)" : " (Chưa chấm xong)");
      btn.addEventListener("click", () => selectItem(idx));
      els.questionPills.appendChild(btn);
    });
  }

  function updateToggleAllButton() {
    const cards = Array.from(els.contextList.querySelectorAll("details.ctx-card"));
    if (!cards.length) {
      els.toggleAllCtxBtn.classList.add("hidden");
      return;
    }
    els.toggleAllCtxBtn.classList.remove("hidden");
    const allOpen = cards.every((d) => d.open);
    els.toggleAllCtxBtn.textContent = allOpen ? "Thu gọn tất cả" : "Mở tất cả";
    cards.forEach((d) => {
      const hint = d.querySelector(".ctx-toggle-hint");
      if (hint) hint.textContent = d.open ? "Thu gọn" : "Xem nội dung";
    });
  }

  function renderContextCards(contexts) {
    els.contextList.innerHTML = "";
    els.contextCount.textContent = `${contexts.length} đoạn`;
    if (!contexts.length) {
      const empty = document.createElement("div");
      empty.className = "empty-box";
      empty.textContent = "Không có đoạn văn bản pháp luật nào được đính kèm cho câu hỏi này.";
      els.contextList.appendChild(empty);
      updateToggleAllButton();
      return;
    }

    contexts.forEach((c) => {
      const card = document.createElement("details");
      card.className = "ctx-card";

      const summary = document.createElement("summary");
      summary.className = "ctx-summary";

      const idxEl = document.createElement("span");
      idxEl.className = "ctx-idx";
      idxEl.textContent = `Đoạn ${c.index}`;
      summary.appendChild(idxEl);

      if (c.doc_number) {
        const docEl = document.createElement("span");
        docEl.className = "ctx-doc";
        docEl.textContent = `Số hiệu văn bản: ${c.doc_number}`;
        summary.appendChild(docEl);
      }

      if (c.hierarchy_path) {
        const hierEl = document.createElement("span");
        hierEl.className = "ctx-hier";
        hierEl.textContent = c.hierarchy_path;
        summary.appendChild(hierEl);
      }

      if (c.effect_note) {
        const pill = document.createElement("span");
        pill.className = "ctx-warn-pill";
        pill.textContent = "Có lưu ý hiệu lực";
        summary.appendChild(pill);
      }

      const hintEl = document.createElement("span");
      hintEl.className = "ctx-toggle-hint";
      hintEl.textContent = "Xem nội dung";
      summary.appendChild(hintEl);

      card.appendChild(summary);

      if (c.related_note) {
        const relEl = document.createElement("div");
        relEl.className = "ctx-alert ctx-alert-info";
        relEl.textContent = `Văn bản có liên quan: ${c.related_note}`;
        card.appendChild(relEl);
      }

      if (c.effect_note) {
        const warnEl = document.createElement("div");
        warnEl.className = "ctx-alert ctx-alert-warn";
        warnEl.textContent = `Lưu ý về hiệu lực văn bản: ${c.effect_note}`;
        card.appendChild(warnEl);
      }

      const body = document.createElement("div");
      body.className = "ctx-body";
      body.textContent = c.content || "";
      card.appendChild(body);

      card.addEventListener("toggle", updateToggleAllButton);
      els.contextList.appendChild(card);
    });
    updateToggleAllButton();
  }

  function renderSelectedErrors() {
    els.selectedErrors.innerHTML = "";
    state.draft.human_error_tags.forEach((code) => {
      const row = document.createElement("div");
      row.className = "selected-tag";

      const label = document.createElement("span");
      label.textContent = ERROR_LABELS[code] || code;
      row.appendChild(label);

      const rm = document.createElement("button");
      rm.type = "button";
      rm.className = "tag-remove";
      rm.textContent = "Bỏ";
      rm.addEventListener("click", () => {
        state.draft.human_error_tags = state.draft.human_error_tags.filter((x) => x !== code);
        renderSelectedErrors();
        persistCurrentGrade(false);
      });
      row.appendChild(rm);

      els.selectedErrors.appendChild(row);
    });
  }

  function syncDraftControls() {
    els.faithSelect.value = state.draft.human_faithfulness || "";
    els.relSelect.value = state.draft.human_relevance || "";
    els.precSelect.value = state.draft.human_precision || "";
    els.errorSelect.value = "";
    els.noteInput.value = state.draft.human_note || "";
    renderSelectedErrors();
  }

  function selectItem(idx) {
    if (!state.items.length) return;
    const safeIdx = Math.max(0, Math.min(state.items.length - 1, idx));
    state.currentIndex = safeIdx;
    const item = state.items[safeIdx];
    const done = isItemComplete(item);

    els.metaOrder.textContent = `Câu ${item.order} / ${state.items.length}`;
    els.metaDone.textContent = done ? "Đã chấm đủ 3 tiêu chí" : "Chưa chấm xong";
    els.metaDone.className = "badge " + (done ? "badge-done" : "badge-neutral");

    els.queryText.textContent = item.query || "(Không có nội dung câu hỏi)";
    renderContextCards(item.contexts || []);
    els.answerText.textContent = item.generated_answer || "(Chưa có câu trả lời)";

    state.draft = {
      human_faithfulness: item.human_faithfulness || "",
      human_relevance: item.human_relevance || "",
      human_precision: item.human_precision || "",
      human_error_tags: Array.isArray(item.human_error_tags) ? [...item.human_error_tags] : [],
      human_note: item.human_note || ""
    };
    syncDraftControls();
    setStatus(done ? "Đã lưu đủ 3 điểm" : "Chưa hoàn tất", done ? "ok" : "");

    els.prevBtn.disabled = safeIdx === 0;
    els.nextBtn.disabled = safeIdx === state.items.length - 1;
    renderPills();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  async function pushRowsToGoogleSheet(rows) {
    if (!state.webhookUrl) return { pushed: false };
    await fetch(state.webhookUrl, {
      method: "POST",
      mode: "no-cors",
      headers: { "Content-Type": "text/plain;charset=utf-8" },
      body: JSON.stringify({
        action: "save_batch",
        code: state.code,
        reviewer_label: state.reviewerLabel,
        submitted_at: new Date().toISOString(),
        rows: rows
      })
    });
    return { pushed: true };
  }

  async function persistCurrentGrade(advanceAfter) {
    if (!state.code || !state.items.length) return;
    const item = state.items[state.currentIndex];
    state.draft.human_faithfulness = els.faithSelect.value;
    state.draft.human_relevance = els.relSelect.value;
    state.draft.human_precision = els.precSelect.value;
    state.draft.human_note = els.noteInput.value.trim();

    item.human_faithfulness = state.draft.human_faithfulness;
    item.human_relevance = state.draft.human_relevance;
    item.human_precision = state.draft.human_precision;
    item.human_error_tags = [...state.draft.human_error_tags];
    item.human_note = state.draft.human_note;
    item.completed = isItemComplete(item);

    saveLocalCache(state.code, item);
    setStatus("Đang lưu...", "");

    try {
      if (state.mode === "server") {
        const res = await fetch("./api/save", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            code: state.code,
            sample_id: item.sample_id,
            human_faithfulness: item.human_faithfulness,
            human_relevance: item.human_relevance,
            human_precision: item.human_precision,
            human_error_tags: item.human_error_tags,
            human_note: item.human_note
          })
        });
        const body = await res.json();
        if (!res.ok) {
          throw new Error(body.error || "Không lưu được dữ liệu.");
        }
      }

      if (state.webhookUrl && item.completed) {
        pushRowsToGoogleSheet([
          {
            sample_id: item.sample_id,
            human_faithfulness: item.human_faithfulness,
            human_relevance: item.human_relevance,
            human_precision: item.human_precision,
            human_error_tags: item.human_error_tags.join(";"),
            human_note: item.human_note
          }
        ]).catch(() => {});
      }

      updateProgress();
      els.metaDone.textContent = item.completed ? "Đã chấm đủ 3 tiêu chí" : "Chưa chấm xong";
      els.metaDone.className = "badge " + (item.completed ? "badge-done" : "badge-neutral");
      renderPills();
      setStatus(item.completed ? "Đã lưu đủ 3 điểm" : "Đã lưu tạm", "ok");

      if (advanceAfter && state.currentIndex + 1 < state.items.length) {
        selectItem(state.currentIndex + 1);
      }
    } catch (err) {
      setStatus(`Lỗi lưu: ${err.message}`, "err");
    }
  }

  function openSubmitModal() {
    const total = state.items.length;
    const completed = state.items.filter(isItemComplete).length;
    els.submitResultText.classList.add("hidden");

    if (completed < total) {
      els.submitSummaryText.textContent =
        `Anh/chị mới chấm xong ${completed} trên ${total} câu. ` +
        `Anh/chị vẫn có thể gửi trước các câu đã chấm lên bảng tổng hợp, hoặc quay lại hoàn tất nốt ${total - completed} câu còn lại rồi nộp một lần.`;
    } else {
      els.submitSummaryText.textContent =
        `Anh/chị đã hoàn thành đủ ${completed} trên ${total} câu hỏi. ` +
        `Bấm xác nhận bên dưới để gửi toàn bộ kết quả lưu vào bảng tổng hợp minh chứng.`;
    }
    els.submitModal.classList.remove("hidden");
  }

  async function confirmSubmitAll() {
    els.confirmSubmitBtn.disabled = true;
    els.submitResultText.classList.remove("hidden", "ok", "err");
    els.submitResultText.textContent = "Đang gửi toàn bộ kết quả đánh giá...";

    const rows = state.items.map((it) => ({
      sample_id: it.sample_id,
      human_faithfulness: it.human_faithfulness || "",
      human_relevance: it.human_relevance || "",
      human_precision: it.human_precision || "",
      human_error_tags: (it.human_error_tags || []).join(";"),
      human_note: it.human_note || ""
    }));

    try {
      if (state.webhookUrl) {
        await pushRowsToGoogleSheet(rows);
        els.submitResultText.classList.add("ok");
        els.submitResultText.textContent =
          "Đã gửi thành công toàn bộ kết quả đánh giá lên bảng tổng hợp. Cảm ơn anh/chị rất nhiều!";
      } else if (state.mode === "server") {
        els.submitResultText.classList.add("ok");
        els.submitResultText.textContent =
          "Toàn bộ kết quả đã được lưu an toàn trên máy chủ. Cảm ơn anh/chị rất nhiều!";
      } else {
        els.submitResultText.classList.add("err");
        els.submitResultText.textContent =
          "Trang này chưa gắn đường dẫn bảng tổng hợp trực tuyến. Vui lòng báo lại cho người gửi đường dẫn.";
      }
    } catch (err) {
      els.submitResultText.classList.add("err");
      els.submitResultText.textContent = `Gửi kết quả chưa thành công: ${err.message}. Vui lòng thử lại.`;
    } finally {
      els.confirmSubmitBtn.disabled = false;
    }
  }

  async function init() {
    await detectRuntimeConfig();

    els.loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      els.loginError.classList.add("hidden");
      els.loginBtn.disabled = true;
      try {
        await loadSessionByCode(els.codeInput.value);
      } catch (err) {
        showLoginError(err.message);
      } finally {
        els.loginBtn.disabled = false;
      }
    });

    els.logoutBtn.addEventListener("click", () => {
      state.code = "";
      state.items = [];
      els.codeInput.value = "";
      els.appView.classList.add("hidden");
      els.loginView.classList.remove("hidden");
      const url = new URL(window.location.href);
      url.searchParams.delete("ma");
      window.history.replaceState({}, "", url.toString());
    });

    [els.faithSelect, els.relSelect, els.precSelect].forEach((sel) => {
      sel.addEventListener("change", () => persistCurrentGrade(false));
    });

    els.errorSelect.addEventListener("change", () => {
      const code = els.errorSelect.value;
      els.errorSelect.value = "";
      if (!code) return;
      if (code === "NONE") {
        state.draft.human_error_tags = ["NONE"];
      } else {
        const next = state.draft.human_error_tags.filter((x) => x !== "NONE");
        if (!next.includes(code)) next.push(code);
        state.draft.human_error_tags = next;
      }
      renderSelectedErrors();
      persistCurrentGrade(false);
    });

    document.querySelectorAll(".filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.filter = btn.dataset.filter;
        document.querySelectorAll(".filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderPills();
      });
    });

    els.prevBtn.addEventListener("click", () => selectItem(state.currentIndex - 1));
    els.nextBtn.addEventListener("click", () => selectItem(state.currentIndex + 1));
    els.toggleAllCtxBtn.addEventListener("click", () => {
      const cards = Array.from(els.contextList.querySelectorAll("details.ctx-card"));
      const shouldOpen = !cards.every((d) => d.open);
      cards.forEach((d) => {
        d.open = shouldOpen;
      });
      updateToggleAllButton();
    });
    els.saveBtn.addEventListener("click", () => persistCurrentGrade(false));
    els.saveNextBtn.addEventListener("click", () => persistCurrentGrade(true));

    els.guideBtn.addEventListener("click", () => els.guideModal.classList.remove("hidden"));
    const closeGuide = () => els.guideModal.classList.add("hidden");
    els.closeGuideBtn.addEventListener("click", closeGuide);
    els.guideBackdrop.addEventListener("click", closeGuide);

    els.submitAllBtn.addEventListener("click", openSubmitModal);
    const closeSubmit = () => els.submitModal.classList.add("hidden");
    els.closeSubmitBtn.addEventListener("click", closeSubmit);
    els.submitBackdrop.addEventListener("click", closeSubmit);
    els.confirmSubmitBtn.addEventListener("click", confirmSubmitAll);

    document.addEventListener("keydown", (e) => {
      if (els.appView.classList.contains("hidden")) return;
      if (e.target && (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) {
        return;
      }
      if (e.key === "ArrowLeft" && state.currentIndex > 0) {
        selectItem(state.currentIndex - 1);
      } else if (e.key === "ArrowRight" && state.currentIndex + 1 < state.items.length) {
        selectItem(state.currentIndex + 1);
      } else if (e.key === "Escape") {
        closeGuide();
        closeSubmit();
      }
    });

    const params = new URLSearchParams(window.location.search);
    const prefillCode = params.get("ma") || params.get("code") || "";
    if (prefillCode) {
      els.codeInput.value = prefillCode;
      try {
        await loadSessionByCode(prefillCode);
      } catch (err) {
        showLoginError(err.message);
      }
    }
  }

  init();
})();
