/**
 * Điểm điều phối chính của ứng dụng Web VietLawBERT:
 * - Khởi tạo trạng thái hệ thống từ `/api/health`.
 * - Chuyển đổi giữa phân hệ Đồ thị Tri thức HIN (2D/3D) và Hỏi đáp Pháp lý (RAG).
 */

import { fetchGraph, fetchHealth } from "./api.js";
import { initChatView } from "./chat.js";
import { GraphExplorerView } from "./graph.js";

let graphView = null;

function initNavigation() {
  const buttons = document.querySelectorAll(".nav-btn[data-view]");
  const views = {
    graph: document.getElementById("view-graph"),
    chat: document.getElementById("view-chat"),
  };

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-view");
      buttons.forEach((b) => b.classList.toggle("active", b === btn));
      Object.entries(views).forEach(([k, el]) => el.classList.toggle("active", k === target));
      if (target === "graph" && graphView) {
        requestAnimationFrame(() => graphView.resize());
      }
    });
  });
}

async function bootstrap() {
  initNavigation();

  const badge = document.getElementById("backend-badge");
  try {
    const [health, graphData] = await Promise.all([fetchHealth(), fetchGraph()]);
    const isMock = health.backend_mode === "MOCK";
    badge.textContent = isMock ? "Chế độ: Giao diện thử nghiệm (MOCK)" : "Chế độ: Hệ thống RAG thật";
    badge.className = `pill ${isMock ? "pill-warn" : "pill-ok"}`;

    initChatView(health);
    graphView = new GraphExplorerView(graphData);
  } catch (err) {
    badge.textContent = "Lỗi kết nối máy chủ";
    badge.className = "pill pill-warn";
    document.getElementById("graph-hud").textContent = `Không tải được dữ liệu từ máy chủ Python: ${err.message}`;
  }
}

bootstrap();
