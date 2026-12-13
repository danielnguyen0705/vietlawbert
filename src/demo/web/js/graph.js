/**
 * Động cơ trực quan hóa Đồ thị Tri thức Pháp lý HIN (2D Phẳng & 3D Quỹ đạo) thuần Canvas.
 *
 * Đặc điểm thiết kế:
 * - Không phụ thuộc CDN bên ngoài: tải tức thời (< 30 ms), chạy ổn định hoàn toàn cục bộ
 *   kể cả khi mất mạng hoặc mở trong trình duyệt tích hợp của IDE.
 * - Khởi tạo bố cục 3D phân tách theo 12 cụm cộng đồng GraphRAG, kết hợp giãn lực lò xo
 *   tất định để hiển thị rõ cấu trúc phân cụm và các cầu nối liên văn bản.
 * - Hỗ trợ chuyển đổi mượt 3D <-> 2D, xoay quỹ đạo bằng chuột, thu phóng, lọc loại quan hệ,
 *   lọc cụm cộng đồng, tìm kiếm văn bản và 3 kịch bản trình diễn trực tiếp.
 */

const CLUSTER_COLORS = [
  "#38bdf8", "#f472b6", "#34d399", "#fbbf24", "#a78bfa", "#fb7185",
  "#2dd4bf", "#f97316", "#60a5fa", "#c084fc", "#4ade80", "#facc15", "#94a3b8",
];

const REL_COLORS = {
  THAY_THE: "#ef4444",
  BAI_BO: "#f43f5e",
  SUA_DOI_BO_SUNG: "#f59e0b",
  QUY_DINH_CHI_TIET_HUONG_DAN: "#38bdf8",
  HUONG_DAN: "#22d3ee",
  DAN_CHIEU: "#94a3b8",
  HOP_NHAT: "#a855f7",
};

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function seededRand(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export class GraphExplorerView {
  constructor(rawData) {
    this.raw = rawData || { nodes: [], links: [], clusters: [] };
    this.canvas = document.getElementById("graph-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.tooltip = document.getElementById("graph-tooltip");

    this.mode = "3d";
    this.showLabels = true;
    this.autoRotate = false;
    this.activeRels = new Set(Object.keys(REL_COLORS));
    this.activeCluster = null;
    this.selectedId = null;
    this.hoveredId = null;
    this.highlightNodes = new Set();
    this.highlightEdges = new Set();

    // Tham số camera 3D/2D
    this.rotY = 0.45;
    this.rotX = 0.25;
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;

    // Dữ liệu nút/cạnh đang hiển thị và tọa độ chiếu màn hình
    this.nodes = [];
    this.links = [];
    this.nodeById = new Map();
    this.projected = [];

    this._dragging = false;
    this._dragMoved = false;
    this._lastX = 0;
    this._lastY = 0;
    this._rafId = null;

    this._initBasePositions();
    this._buildControls();
    this._bindEvents();
    this.rebuildVisibleGraph();
    this.resize();
    this._startLoop();
  }

  _initBasePositions() {
    const rand = seededRand(20261214);
    const totalClusters = Math.max(1, (this.raw.clusters || []).length + 1);
    const clusterCenters = new Map();

    // Phân bổ tâm 12 cụm đều trên mặt cầu Fibonacci 3D để các cụm tách rõ ngay khi mở
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    for (let c = 0; c < totalClusters; c++) {
      const y = 1 - (c / Math.max(1, totalClusters - 1)) * 2;
      const r = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = goldenAngle * c;
      const radius = 240;
      clusterCenters.set(c, {
        x: Math.cos(theta) * r * radius,
        y: y * radius * 0.85,
        z: Math.sin(theta) * r * radius,
      });
    }

    // Gán tọa độ 3D ban đầu theo cụm + giãn nhẹ theo bậc nút
    const posMap = new Map();
    for (const n of this.raw.nodes) {
      const center = clusterCenters.get(n.cluster ?? 0) || { x: 0, y: 0, z: 0 };
      const spread = Math.max(35, 115 - Math.sqrt(n.degree || 1) * 8);
      const a = rand() * Math.PI * 2;
      const b = (rand() - 0.5) * Math.PI;
      const dist = (0.25 + rand() * 0.75) * spread;
      posMap.set(n.id, {
        x: center.x + Math.cos(a) * Math.cos(b) * dist,
        y: center.y + Math.sin(b) * dist,
        z: center.z + Math.sin(a) * Math.cos(b) * dist,
      });
    }

    // 45 bước giãn lò xo nhanh trên toàn bộ cạnh để các nút liên kết xích lại gần nhau tự nhiên
    for (let iter = 0; iter < 45; iter++) {
      const step = 0.08 * (1 - iter / 55);
      for (const l of this.raw.links) {
        const p1 = posMap.get(l.source);
        const p2 = posMap.get(l.target);
        if (!p1 || !p2) continue;
        const dx = p2.x - p1.x;
        const dy = p2.y - p1.y;
        const dz = p2.z - p1.z;
        const d = Math.hypot(dx, dy, dz) || 1;
        const targetLen = 48;
        const force = ((d - targetLen) / d) * step;
        p1.x += dx * force * 0.5;
        p1.y += dy * force * 0.5;
        p1.z += dz * force * 0.5;
        p2.x -= dx * force * 0.5;
        p2.y -= dy * force * 0.5;
        p2.z -= dz * force * 0.5;
      }
      // Kéo nhẹ về tâm cụm để giữ hình khối GraphRAG rõ ràng
      for (const n of this.raw.nodes) {
        const p = posMap.get(n.id);
        const c = clusterCenters.get(n.cluster ?? 0);
        if (!p || !c) continue;
        p.x += (c.x - p.x) * 0.03;
        p.y += (c.y - p.y) * 0.03;
        p.z += (c.z - p.z) * 0.03;
      }
    }

    for (const n of this.raw.nodes) {
      const p = posMap.get(n.id);
      n.x = p.x;
      n.y = p.y;
      n.z = p.z;
    }
  }

  _buildControls() {
    const relContainer = document.getElementById("rel-filter-list");
    relContainer.innerHTML = Object.entries(REL_COLORS)
      .map(([rtype, col]) => {
        const cnt = this.raw.links.filter((l) => l.type === rtype).length;
        if (!cnt) return "";
        return `
          <label class="filter-row">
            <input type="checkbox" checked data-rel="${rtype}" />
            <span class="swatch-line" style="background:${col}"></span>
            <span class="filter-label">${rtype}</span>
            <span class="filter-count">${cnt}</span>
          </label>
        `;
      })
      .join("");

    relContainer.querySelectorAll("input[data-rel]").forEach((cb) => {
      cb.addEventListener("change", () => {
        const r = cb.getAttribute("data-rel");
        if (cb.checked) this.activeRels.add(r);
        else this.activeRels.delete(r);
        this.rebuildVisibleGraph();
      });
    });

    const clusterContainer = document.getElementById("cluster-filter-list");
    clusterContainer.innerHTML = (this.raw.clusters || [])
      .map((c) => {
        const col = CLUSTER_COLORS[c.cluster_id % CLUSTER_COLORS.length];
        return `
          <div class="filter-row" data-cluster="${c.cluster_id}" title="${escapeHtml(c.hub_title)}">
            <span class="swatch-dot" style="background:${col}"></span>
            <span class="filter-label">Cụm ${String(c.cluster_id + 1).padStart(2, "0")}: ${escapeHtml(c.hub_doc)}</span>
            <span class="filter-count">${c.size}</span>
          </div>
        `;
      })
      .join("");

    clusterContainer.querySelectorAll("[data-cluster]").forEach((row) => {
      row.addEventListener("click", () => {
        const cid = Number(row.getAttribute("data-cluster"));
        this.activeCluster = this.activeCluster === cid ? null : cid;
        clusterContainer.querySelectorAll("[data-cluster]").forEach((el) => el.classList.remove("selected"));
        if (this.activeCluster !== null) row.classList.add("selected");
        this.clearSelection();
        this.rebuildVisibleGraph();
      });
    });
  }

  _bindEvents() {
    window.addEventListener("resize", () => this.resize());

    document.getElementById("btn-mode-3d").addEventListener("click", () => this.setMode("3d"));
    document.getElementById("btn-mode-2d").addEventListener("click", () => this.setMode("2d"));
    document.getElementById("btn-reset-graph").addEventListener("click", () => this.resetView());

    document.getElementById("chk-labels").addEventListener("change", (ev) => {
      this.showLabels = ev.target.checked;
    });
    document.getElementById("chk-autorotate").addEventListener("change", (ev) => {
      this.autoRotate = ev.target.checked;
    });

    const searchInput = document.getElementById("graph-search");
    searchInput.addEventListener("input", () => this._onSearch(searchInput.value));

    document.querySelectorAll("[data-demo-rel]").forEach((btn) => {
      btn.addEventListener("click", () => this.runDemoChain(btn.getAttribute("data-demo-rel")));
    });

    // Tương tác chuột trên Canvas
    this.canvas.addEventListener("mousedown", (ev) => {
      this._dragging = true;
      this._dragMoved = false;
      this._lastX = ev.clientX;
      this._lastY = ev.clientY;
    });

    window.addEventListener("mouseup", () => {
      this._dragging = false;
    });

    this.canvas.addEventListener("mousemove", (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;

      if (this._dragging) {
        const dx = ev.clientX - this._lastX;
        const dy = ev.clientY - this._lastY;
        if (Math.hypot(dx, dy) > 2) this._dragMoved = true;
        this._lastX = ev.clientX;
        this._lastY = ev.clientY;

        if (this.mode === "3d" && !ev.shiftKey) {
          this.rotY += dx * 0.007;
          this.rotX = Math.max(-1.4, Math.min(1.4, this.rotX + dy * 0.007));
        } else {
          this.panX += dx;
          this.panY += dy;
        }
        return;
      }

      const hit = this._hitTest(mx, my);
      this.hoveredId = hit ? hit.node.id : null;
      if (hit) {
        this.tooltip.classList.remove("hidden");
        this.tooltip.style.left = `${Math.min(rect.width - 310, mx + 14)}px`;
        this.tooltip.style.top = `${Math.max(12, my - 10)}px`;
        this.tooltip.innerHTML = `
          <div><strong>${escapeHtml(hit.node.id)}</strong> (Cụm ${hit.node.cluster + 1})</div>
          <div style="margin-top:3px;">${escapeHtml(hit.node.title)}</div>
          <div style="margin-top:3px;color:#94a3b8;">${escapeHtml(hit.node.doc_type)} | ${escapeHtml(hit.node.status)}</div>
        `;
      } else {
        this.tooltip.classList.add("hidden");
      }
    });

    this.canvas.addEventListener("click", (ev) => {
      if (this._dragMoved) return;
      const rect = this.canvas.getBoundingClientRect();
      const hit = this._hitTest(ev.clientX - rect.left, ev.clientY - rect.top);
      if (hit) {
        this.selectNode(hit.node.id);
      } else {
        this.clearSelection();
      }
    });

    this.canvas.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        const factor = ev.deltaY < 0 ? 1.12 : 0.89;
        this.zoom = Math.max(0.35, Math.min(4.5, this.zoom * factor));
      },
      { passive: false }
    );
  }

  resize() {
    const stage = this.canvas.parentElement;
    if (!stage) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(300, stage.clientWidth);
    const h = Math.max(300, stage.clientHeight);
    this.canvas.width = Math.floor(w * dpr);
    this.canvas.height = Math.floor(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.width = w;
    this.height = h;
  }

  setMode(mode) {
    this.mode = mode;
    document.getElementById("btn-mode-3d").classList.toggle("active", mode === "3d");
    document.getElementById("btn-mode-2d").classList.toggle("active", mode === "2d");
    this.panX = 0;
    this.panY = 0;
  }

  resetView() {
    this.activeCluster = null;
    this.rotY = 0.45;
    this.rotX = 0.25;
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    document.querySelectorAll("#cluster-filter-list [data-cluster]").forEach((el) => el.classList.remove("selected"));
    this.clearSelection();
    this.rebuildVisibleGraph();
  }

  rebuildVisibleGraph() {
    let links = this.raw.links.filter((l) => this.activeRels.has(l.type));
    let nodes = this.raw.nodes;

    if (this.activeCluster !== null) {
      const keep = new Set(nodes.filter((n) => n.cluster === this.activeCluster).map((n) => n.id));
      nodes = nodes.filter((n) => keep.has(n.id));
      links = links.filter((l) => keep.has(l.source) && keep.has(l.target));
    } else {
      const used = new Set();
      for (const l of links) {
        used.add(l.source);
        used.add(l.target);
      }
      nodes = nodes.filter((n) => used.has(n.id));
    }

    this.nodes = nodes;
    this.links = links;
    this.nodeById = new Map(nodes.map((n) => [n.id, n]));

    document.getElementById("stat-nodes").textContent = nodes.length.toLocaleString("vi-VN");
    document.getElementById("stat-edges").textContent = links.length.toLocaleString("vi-VN");
  }

  clearSelection() {
    this.selectedId = null;
    this.highlightNodes.clear();
    this.highlightEdges.clear();
    const insp = document.getElementById("node-inspector");
    insp.className = "inspector-empty";
    insp.textContent = "Chọn một nút trên đồ thị hoặc bấm một kịch bản trình diễn bên trái để xem siêu dữ liệu và các quan hệ pháp lý.";
    const rels = document.getElementById("node-relations");
    rels.className = "rel-list inspector-empty";
    rels.textContent = "Chưa có văn bản nào được chọn.";
  }

  selectNode(nodeId) {
    const node = this.nodeById.get(nodeId);
    if (!node) return;

    this.selectedId = nodeId;
    this.highlightNodes.clear();
    this.highlightEdges.clear();
    this.highlightNodes.add(nodeId);

    const directRels = [];
    for (const l of this.links) {
      if (l.source === nodeId || l.target === nodeId) {
        this.highlightEdges.add(l);
        this.highlightNodes.add(l.source);
        this.highlightNodes.add(l.target);
        directRels.push({
          dir: l.source === nodeId ? "OUT" : "IN",
          other: l.source === nodeId ? l.target : l.source,
          type: l.type,
        });
      }
    }

    // Căn góc nhìn hướng về nút vừa chọn
    if (this.mode === "2d") {
      this.panX = -node.x * this.zoom;
      this.panY = -node.y * this.zoom;
    } else {
      this.rotY = Math.atan2(-node.x, node.z || 1);
      this.zoom = Math.max(this.zoom, 1.35);
    }

    const insp = document.getElementById("node-inspector");
    const isExpired = String(node.status || "").toLowerCase().includes("hết");
    insp.className = "";
    insp.innerHTML = `
      <div class="inspector-id">${escapeHtml(node.id)}</div>
      <div class="tag-row">
        <span class="tag">Cụm ${String(node.cluster + 1).padStart(2, "0")}</span>
        <span class="tag">${escapeHtml(node.doc_type)} (Bậc ${node.legal_rank})</span>
        <span class="tag ${isExpired ? "tag-expired" : "tag-active"}">${escapeHtml(node.status)}</span>
      </div>
      <div class="inspector-title">${escapeHtml(node.title)}</div>
      <div class="inspector-meta">
        Bậc kết nối mẫu: <strong>${node.degree}</strong> | Toàn văn trong kho: <strong>${node.has_full_text ? "Có" : "Chỉ siêu dữ liệu"}</strong>
      </div>
    `;

    const relBox = document.getElementById("node-relations");
    if (!directRels.length) {
      relBox.className = "rel-list inspector-empty";
      relBox.textContent = "Không có liên kết phù hợp bộ lọc hiện tại.";
      return;
    }
    relBox.className = "rel-list";
    relBox.innerHTML = directRels
      .slice(0, 60)
      .map((r) => {
        const col = REL_COLORS[r.type] || "#94a3b8";
        const arrow = r.dir === "OUT" ? "->" : "<-";
        return `
          <div class="rel-item" data-jump="${escapeHtml(r.other)}">
            <div class="rel-type" style="color:${col}">${arrow} ${escapeHtml(r.type)}</div>
            <div class="rel-target">${escapeHtml(r.other)}</div>
          </div>
        `;
      })
      .join("");

    relBox.querySelectorAll("[data-jump]").forEach((el) => {
      el.addEventListener("click", () => this.selectNode(el.getAttribute("data-jump")));
    });
  }

  runDemoChain(relType) {
    this.activeCluster = null;
    this.activeRels.add(relType);
    const cb = document.querySelector(`#rel-filter-list input[data-rel="${relType}"]`);
    if (cb) cb.checked = true;
    document.querySelectorAll("#cluster-filter-list [data-cluster]").forEach((el) => el.classList.remove("selected"));
    this.rebuildVisibleGraph();

    const counts = new Map();
    for (const l of this.links) {
      if (l.type === relType) {
        counts.set(l.source, (counts.get(l.source) || 0) + 1);
        counts.set(l.target, (counts.get(l.target) || 0) + 1);
      }
    }
    let bestId = null;
    let bestCnt = -1;
    for (const [id, cnt] of counts.entries()) {
      if (cnt > bestCnt) {
        bestCnt = cnt;
        bestId = id;
      }
    }
    if (bestId) this.selectNode(bestId);
  }

  _onSearch(rawQuery) {
    const box = document.getElementById("graph-search-results");
    const q = (rawQuery || "").trim().toLowerCase();
    if (!q) {
      box.innerHTML = "";
      return;
    }
    const hits = this.nodes
      .filter((n) => n.id.toLowerCase().includes(q) || String(n.title || "").toLowerCase().includes(q))
      .slice(0, 10);

    box.innerHTML = hits
      .map(
        (n) => `
          <div class="search-item" data-pick="${escapeHtml(n.id)}">
            <div class="search-id">${escapeHtml(n.id)}</div>
            <div class="search-title">${escapeHtml(n.title)}</div>
          </div>
        `
      )
      .join("");

    box.querySelectorAll("[data-pick]").forEach((el) => {
      el.addEventListener("click", () => this.selectNode(el.getAttribute("data-pick")));
    });
  }

  _project(node) {
    const cx = this.width * 0.5 + this.panX;
    const cy = this.height * 0.5 + this.panY;

    if (this.mode === "2d") {
      const scale = this.zoom * 0.95;
      return {
        sx: cx + node.x * scale,
        sy: cy + node.y * scale,
        depth: 0,
        scale,
      };
    }

    // Phép xoay 3D quanh trục Y và X + chiếu phối cảnh
    const cosY = Math.cos(this.rotY);
    const sinY = Math.sin(this.rotY);
    const cosX = Math.cos(this.rotX);
    const sinX = Math.sin(this.rotX);

    const x1 = node.x * cosY - node.z * sinY;
    const z1 = node.x * sinY + node.z * cosY;
    const y2 = node.y * cosX - z1 * sinX;
    const z2 = node.y * sinX + z1 * cosX;

    const fov = 760;
    const camZ = 680 / this.zoom;
    const denom = Math.max(120, camZ + z2);
    const perspective = fov / denom;

    return {
      sx: cx + x1 * perspective,
      sy: cy + y2 * perspective,
      depth: z2,
      scale: perspective,
    };
  }

  _hitTest(mx, my) {
    for (let i = this.projected.length - 1; i >= 0; i--) {
      const item = this.projected[i];
      const r = Math.max(6, item.radius + 3);
      if (Math.hypot(mx - item.sx, my - item.sy) <= r) {
        return item;
      }
    }
    return null;
  }

  _drawFrame() {
    if (this.mode === "3d" && this.autoRotate && !this._dragging) {
      this.rotY += 0.003;
    }

    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.width, this.height);

    const projMap = new Map();
    const list = [];
    for (const n of this.nodes) {
      const p = this._project(n);
      const baseR = Math.max(2.6, Math.min(9.5, 2.2 + Math.sqrt(n.degree || 1) * 0.95));
      const radius = baseR * Math.max(0.55, Math.min(1.6, p.scale)) * (n.id === this.selectedId ? 1.45 : 1.0);
      const item = { node: n, sx: p.sx, sy: p.sy, depth: p.depth, scale: p.scale, radius };
      projMap.set(n.id, item);
      list.push(item);
    }

    // Vẽ cạnh trước (nền -> nổi bật)
    for (const l of this.links) {
      const a = projMap.get(l.source);
      const b = projMap.get(l.target);
      if (!a || !b) continue;

      const isHi = this.highlightEdges.has(l);
      if (this.selectedId && !isHi) {
        ctx.strokeStyle = "rgba(71, 85, 105, 0.07)";
        ctx.lineWidth = 0.5;
      } else {
        ctx.strokeStyle = REL_COLORS[l.type] || "#64748b";
        ctx.globalAlpha = isHi ? 0.92 : 0.28;
        ctx.lineWidth = isHi ? 1.8 : 0.7;
      }

      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();

      // Vẽ mũi tên hướng cho các cạnh nổi bật
      if (isHi) {
        const ang = Math.atan2(b.sy - a.sy, b.sx - a.sx);
        const ax = b.sx - Math.cos(ang) * (b.radius + 4);
        const ay = b.sy - Math.sin(ang) * (b.radius + 4);
        ctx.fillStyle = REL_COLORS[l.type] || "#e2e8f0";
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax - 7 * Math.cos(ang - 0.42), ay - 7 * Math.sin(ang - 0.42));
        ctx.lineTo(ax - 7 * Math.cos(ang + 0.42), ay - 7 * Math.sin(ang + 0.42));
        ctx.closePath();
        ctx.fill();
      }
      ctx.globalAlpha = 1.0;
    }

    // Sắp xếp nút từ xa đến gần (Painter's algorithm cho chiều sâu 3D)
    list.sort((u, v) => v.depth - u.depth);
    this.projected = list;

    for (const item of list) {
      const n = item.node;
      const isSelected = n.id === this.selectedId;
      const isHovered = n.id === this.hoveredId;
      const isNeighbor = this.highlightNodes.has(n.id);
      const dimmed = Boolean(this.selectedId && !isNeighbor);

      const baseCol = CLUSTER_COLORS[(n.cluster ?? 0) % CLUSTER_COLORS.length];
      ctx.beginPath();
      ctx.arc(item.sx, item.sy, item.radius, 0, Math.PI * 2);
      ctx.fillStyle = isSelected ? "#ffffff" : dimmed ? "rgba(71, 85, 105, 0.25)" : baseCol;
      ctx.fill();

      if (isSelected || isHovered || isNeighbor) {
        ctx.strokeStyle = isSelected ? "#38bdf8" : "#e2e8f0";
        ctx.lineWidth = isSelected ? 2.2 : 1.0;
        ctx.stroke();
      }

      // Nhãn số hiệu cho nút trung tâm hoặc nút đang chọn/lân cận
      const showThisLabel =
        isSelected ||
        isHovered ||
        (this.selectedId && isNeighbor) ||
        (this.showLabels && !this.selectedId && n.degree >= 16);

      if (showThisLabel) {
        ctx.font = `${isSelected ? "700 12px" : "600 10.5px"} "Be Vietnam Pro", system-ui, sans-serif`;
        ctx.fillStyle = isSelected ? "#ffffff" : "#cbd5e1";
        ctx.fillText(n.id, item.sx + item.radius + 4, item.sy + 3.5);
      }
    }
  }

  _startLoop() {
    const tick = () => {
      this._drawFrame();
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }
}
