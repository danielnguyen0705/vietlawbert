(function () {
  "use strict";

  const ERROR_TAGS = [
    { code: "NONE", desc: "Không có lỗi đáng kể" },
    { code: "E1", desc: "E1: Sai cấp/thẩm quyền (TW vs Địa phương)" },
    { code: "E2", desc: "E2: Sai chế tài/mức phạt" },
    { code: "E3", desc: "E3: Sai điều/khoản chi tiết" },
    { code: "E4", desc: "E4: Sai phiên bản văn bản (gốc vs sửa đổi/VBHN)" },
    { code: "E5", desc: "E5: Lệch lĩnh vực do trùng từ khóa" },
    { code: "E6", desc: "E6: Sai loại văn bản" },
    { code: "E7", desc: "E7: Sai mốc hiệu lực / nhầm ngày hiệu lực" },
    { code: "E8", desc: "E8: Sai loại yêu cầu câu hỏi" },
    { code: "E9", desc: "E9: Thiếu chi tiết / cắt cụt" },
    { code: "E10", desc: "E10: Không truy hồi được căn cứ liên quan" }
  ];

  const state = {
    sheets: [],
    currentSheet: "",
    items: [],
    currentIndex: 0,
    filter: "all",
    draft: {
      human_faithfulness: "",
      human_relevance: "",
      human_precision: "",
      human_error_tags: [],
      human_note: ""
    },
    saving: false
  };

  const els = {
    sheetSelect: document.getElementById("sheetSelect"),
    progressText: document.getElementById("progressText"),
    progressFill: document.getElementById("progressFill"),
    downloadLink: document.getElementById("downloadLink"),
    questionPills: document.getElementById("questionPills"),
    prevBtn: document.getElementById("prevBtn"),
    nextBtn: document.getElementById("nextBtn"),
    emptyState: document.getElementById("emptyState"),
    sampleContent: document.getElementById("sampleContent"),
    metaOrder: document.getElementById("metaOrder"),
    metaQid: document.getElementById("metaQid"),
    metaDataset: document.getElementById("metaDataset"),
    metaDrift: document.getElementById("metaDrift"),
    queryText: document.getElementById("queryText"),
    contextCount: document.getElementById("contextCount"),
    contextList: document.getElementById("contextList"),
    answerText: document.getElementById("answerText"),
    saveStatus: document.getElementById("saveStatus"),
    errorTagGrid: document.getElementById("errorTagGrid"),
    noteInput: document.getElementById("noteInput"),
    saveBtn: document.getElementById("saveBtn"),
    saveNextBtn: document.getElementById("saveNextBtn"),
    rubricBtn: document.getElementById("rubricBtn"),
    rubricModal: document.getElementById("rubricModal"),
    rubricBackdrop: document.getElementById("rubricBackdrop"),
    closeRubricBtn: document.getElementById("closeRubricBtn"),
    rubricContent: document.getElementById("rubricContent")
  };

  function setStatus(text, kind) {
    els.saveStatus.textContent = text;
    els.saveStatus.className = "save-status" + (kind ? " " + kind : "");
  }

  async function apiJson(url, options) {
    const res = await fetch(url, options);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Yêu cầu thất bại.");
    }
    return data;
  }

  function renderErrorTagButtons() {
    els.errorTagGrid.innerHTML = "";
    ERROR_TAGS.forEach((t) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tag-chip";
      btn.dataset.code = t.code;
      btn.textContent = t.code;
      btn.title = t.desc;
      btn.addEventListener("click", () => toggleErrorTag(t.code));
      els.errorTagGrid.appendChild(btn);
    });
  }

  function syncDraftControls() {
    document.querySelectorAll(".score-group").forEach((group) => {
      const field = group.dataset.field;
      const val = state.draft[field];
      group.querySelectorAll(".score-btn").forEach((btn) => {
        btn.classList.toggle("selected", btn.dataset.val === val);
      });
    });

    const tagSet = new Set(state.draft.human_error_tags);
    els.errorTagGrid.querySelectorAll(".tag-chip").forEach((btn) => {
      btn.classList.toggle("selected", tagSet.has(btn.dataset.code));
    });

    els.noteInput.value = state.draft.human_note || "";
  }

  function toggleErrorTag(code) {
    let tags = [...state.draft.human_error_tags];
    if (code === "NONE") {
      tags = tags.includes("NONE") ? [] : ["NONE"];
    } else {
      tags = tags.filter((x) => x !== "NONE");
      if (tags.includes(code)) {
        tags = tags.filter((x) => x !== code);
      } else {
        tags.push(code);
      }
    }
    state.draft.human_error_tags = tags;
    syncDraftControls();
    persistCurrentGrade(false);
  }

  function updateProgress(completed, total) {
    const pct = total > 0 ? Math.round((completed / total) * 100) : 0;
    els.progressText.textContent = `${completed} / ${total} đã chấm (${pct}%)`;
    els.progressFill.style.width = `${pct}%`;

    const opt = Array.from(els.sheetSelect.options).find((o) => o.value === state.currentSheet);
    if (opt) {
      const meta = state.sheets.find((s) => s.name === state.currentSheet);
      if (meta) {
        meta.completed = completed;
        opt.textContent = `${meta.label} (${completed}/${total})`;
      }
    }
  }

  function visibleIndices() {
    const out = [];
    state.items.forEach((it, idx) => {
      if (state.filter === "pending" && it.completed) return;
      out.push(idx);
    });
    return out;
  }

  function renderPills() {
    els.questionPills.innerHTML = "";
    const indices = visibleIndices();
    indices.forEach((idx) => {
      const it = state.items[idx];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pill" + (it.completed ? " done" : "") + (idx === state.currentIndex ? " active" : "");
      btn.textContent = String(it.order);
      btn.title = `Câu ${it.order} — ${it.qid || it.sample_id}` + (it.completed ? " (Đã chấm)" : " (Chưa chấm)");
      btn.addEventListener("click", () => selectItem(idx));
      els.questionPills.appendChild(btn);
    });
  }

  function renderContextCards(contexts) {
    els.contextList.innerHTML = "";
    els.contextCount.textContent = `${contexts.length} đoạn`;
    if (!contexts.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = "Không có đoạn ngữ cảnh nào cho mẫu này.";
      els.contextList.appendChild(empty);
      return;
    }

    contexts.forEach((c) => {
      const card = document.createElement("div");
      card.className = "ctx-card";

      const head = document.createElement("div");
      head.className = "ctx-head";

      const idxEl = document.createElement("span");
      idxEl.className = "ctx-idx";
      idxEl.textContent = `Đoạn ${c.index}`;
      head.appendChild(idxEl);

      if (c.doc_number) {
        const docEl = document.createElement("span");
        docEl.className = "ctx-doc";
        docEl.textContent = `Văn bản: ${c.doc_number}`;
        head.appendChild(docEl);
      }

      if (c.hierarchy_path) {
        const hierEl = document.createElement("span");
        hierEl.className = "ctx-hier";
        hierEl.textContent = c.hierarchy_path;
        head.appendChild(hierEl);
      }
      card.appendChild(head);

      if (c.bridge) {
        const bridgeEl = document.createElement("div");
        bridgeEl.className = "ctx-alert ctx-alert-bridge";
        bridgeEl.textContent = `Cầu nối đồ thị: ${c.bridge}`;
        card.appendChild(bridgeEl);
      }

      if (c.temporal_warning) {
        const warnEl = document.createElement("div");
        warnEl.className = "ctx-alert ctx-alert-warn";
        warnEl.textContent = `Cảnh báo hiệu lực Neo4j: ${c.temporal_warning}`;
        card.appendChild(warnEl);
      }

      const body = document.createElement("div");
      body.className = "ctx-body";
      body.textContent = c.content || "";
      card.appendChild(body);

      els.contextList.appendChild(card);
    });
  }

  function selectItem(idx) {
    if (!state.items.length) {
      els.emptyState.classList.remove("hidden");
      els.sampleContent.classList.add("hidden");
      return;
    }
    const safeIdx = Math.max(0, Math.min(state.items.length - 1, idx));
    state.currentIndex = safeIdx;
    const item = state.items[safeIdx];

    els.emptyState.classList.add("hidden");
    els.sampleContent.classList.remove("hidden");

    els.metaOrder.textContent = `Câu ${item.order} / ${state.items.length}`;
    els.metaQid.textContent = `Mã: ${item.qid || item.sample_id}`;
    els.metaDataset.textContent = item.dataset ? `Tập: ${item.dataset}` : "Tập: RQ4";

    const drift = item.drift_status || "Chưa phân loại";
    els.metaDrift.textContent = `Phân tầng: ${drift}`;
    els.metaDrift.className =
      "badge " +
      (drift.toLowerCase().includes("drift") || drift.toLowerCase().includes("temporal")
        ? "badge-warn"
        : "badge-info");

    els.queryText.textContent = item.query || "(Trống)";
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
    setStatus(item.completed ? "Đã chấm đủ" : "Chưa hoàn tất", item.completed ? "ok" : "");

    els.prevBtn.disabled = safeIdx === 0;
    els.nextBtn.disabled = safeIdx === state.items.length - 1;
    renderPills();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  async function persistCurrentGrade(advanceAfter) {
    if (!state.currentSheet || !state.items.length) return;
    const item = state.items[state.currentIndex];
    state.draft.human_note = els.noteInput.value;

    setStatus("Đang lưu...", "");
    try {
      const res = await apiJson(`/api/sheet/${encodeURIComponent(state.currentSheet)}/save`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sample_id: item.sample_id,
          human_faithfulness: state.draft.human_faithfulness,
          human_relevance: state.draft.human_relevance,
          human_precision: state.draft.human_precision,
          human_error_tags: state.draft.human_error_tags,
          human_note: state.draft.human_note
        })
      });

      item.human_faithfulness = state.draft.human_faithfulness;
      item.human_relevance = state.draft.human_relevance;
      item.human_precision = state.draft.human_precision;
      item.human_error_tags = [...state.draft.human_error_tags];
      item.human_note = state.draft.human_note;
      item.completed = Boolean(res.item_completed);

      updateProgress(res.completed, res.total);
      renderPills();
      setStatus(item.completed ? "Đã lưu (đủ 3 điểm)" : "Đã lưu nháp", "ok");

      if (advanceAfter && state.currentIndex + 1 < state.items.length) {
        selectItem(state.currentIndex + 1);
      }
    } catch (err) {
      setStatus(`Lỗi lưu: ${err.message}`, "err");
    }
  }

  async function loadSheet(name) {
    state.currentSheet = name;
    els.downloadLink.href = `/api/sheet/${encodeURIComponent(name)}/download`;
    els.downloadLink.setAttribute("download", name);

    const data = await apiJson(`/api/sheet/${encodeURIComponent(name)}`);
    state.items = data.items || [];
    updateProgress(data.completed || 0, data.total || 0);

    const firstPending = state.items.findIndex((it) => !it.completed);
    selectItem(firstPending >= 0 ? firstPending : 0);
  }

  async function init() {
    renderErrorTagButtons();

    document.querySelectorAll(".score-group").forEach((group) => {
      const field = group.dataset.field;
      group.querySelectorAll(".score-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.draft[field] = btn.dataset.val;
          syncDraftControls();
          persistCurrentGrade(false);
        });
      });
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
    els.saveBtn.addEventListener("click", () => persistCurrentGrade(false));
    els.saveNextBtn.addEventListener("click", () => persistCurrentGrade(true));

    els.sheetSelect.addEventListener("change", () => {
      if (els.sheetSelect.value) {
        loadSheet(els.sheetSelect.value);
      }
    });

    els.rubricBtn.addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/rubric");
        els.rubricContent.textContent = res.markdown || "";
      } catch (err) {
        els.rubricContent.textContent = `Không tải được hướng dẫn: ${err.message}`;
      }
      els.rubricModal.classList.remove("hidden");
    });

    const closeModal = () => els.rubricModal.classList.add("hidden");
    els.closeRubricBtn.addEventListener("click", closeModal);
    els.rubricBackdrop.addEventListener("click", closeModal);

    document.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) {
        return;
      }
      if (e.key === "ArrowLeft" && state.currentIndex > 0) {
        selectItem(state.currentIndex - 1);
      } else if (e.key === "ArrowRight" && state.currentIndex + 1 < state.items.length) {
        selectItem(state.currentIndex + 1);
      } else if (e.key === "Escape") {
        closeModal();
      }
    });

    try {
      const data = await apiJson("/api/annotators");
      state.sheets = data.sheets || [];
      els.sheetSelect.innerHTML = "";
      if (!state.sheets.length) {
        els.emptyState.classList.remove("hidden");
        els.sampleContent.classList.add("hidden");
        return;
      }
      state.sheets.forEach((s) => {
        const opt = document.createElement("option");
        opt.value = s.name;
        opt.textContent = `${s.label} (${s.completed}/${s.total})`;
        els.sheetSelect.appendChild(opt);
      });
      await loadSheet(state.sheets[0].name);
    } catch (err) {
      els.emptyState.classList.remove("hidden");
      els.emptyState.textContent = `Không tải được danh sách phiếu chấm: ${err.message}`;
    }
  }

  init();
})();
