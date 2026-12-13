/**
 * Giao tiếp REST API giữa giao diện Web và tầng dịch vụ Python (`src/demo/app.py`).
 */

async function requestJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

export function fetchHealth() {
  return requestJson("/api/health");
}

export function fetchGraph() {
  return requestJson("/api/graph");
}

export function sendChatQuery({ query, mode, top_k }) {
  return requestJson("/api/chat", {
    method: "POST",
    body: JSON.stringify({ query, mode, top_k }),
  });
}

export function sendFeedback({ query, answer, rating, comment = "", mode }) {
  return requestJson("/api/feedback", {
    method: "POST",
    body: JSON.stringify({ query, answer, rating, comment, mode }),
  });
}
