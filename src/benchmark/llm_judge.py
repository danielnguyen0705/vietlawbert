"""
Bộ thẩm định chất lượng sinh câu trả lời pháp lý bằng LLM-as-a-Judge (RQ4).

Vai trò trong kiến trúc đánh giá:
- Chấm định lượng 3 tiêu chí theo chuẩn Ragas / G-Eval: `Faithfulness` (trung thực ngữ cảnh),
  `Answer_Relevance` (đúng trọng tâm câu hỏi) và `Context_Precision` (độ hữu ích ngữ cảnh).
- Đảm bảo tính trung thực thống kê: khi API lỗi hoặc phản hồi không phân tích được sang
  điểm hợp lệ trong [0, 1], mẫu được gắn cờ `judge_failed=True` và loại khỏi phép tính trung
  bình (kèm báo cáo rõ `Failed_Judge_Samples`), tuyệt đối không chèn điểm giả 0,50 vào trung bình.
"""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from openai import OpenAI

from configs.config import config
from configs.logging_config import get_subsystem_logger
from configs.paths import BENCHMARK_RESULTS_DIR

logger = get_subsystem_logger("benchmark", "llm_judge")

JUDGE_PROMPT_TEMPLATE = """Bạn là một chuyên gia thẩm định hệ thống hỏi đáp Pháp luật (Legal RAG Judge).
Nhiệm vụ của bạn là đánh giá khách quan câu trả lời của mô hình dựa trên câu hỏi và ngữ cảnh trích dẫn.

[DỮ LIỆU ĐÁNH GIÁ]
1. Câu hỏi (Query): {query}
2. Ngữ cảnh cung cấp (Contexts): {contexts}
3. Câu trả lời (Answer): {answer}

[TIÊU CHÍ ĐÁNH GIÁ]
1. Faithfulness (0.0 - 1.0): Mọi luận điểm trong câu trả lời có hoàn toàn dựa trên ngữ cảnh hay không? Có hiện tượng bịa đặt/ảo giác không? (1.0 = hoàn toàn trung thực với ngữ cảnh).
2. Answer_Relevance (0.0 - 1.0): Câu trả lời có giải quyết trực tiếp và đầy đủ trọng tâm câu hỏi không? (1.0 = đúng trọng tâm tuyệt đối).
3. Context_Precision (0.0 - 1.0): Các ngữ cảnh trích dẫn có thực sự liên quan và hữu ích để trả lời câu hỏi không? (1.0 = toàn bộ ngữ cảnh đều có giá trị).

Trả về kết quả DUY NHẤT dưới định dạng JSON sau (không thêm bất kỳ lời dẫn nào):
{{
  "faithfulness": <float>,
  "answer_relevance": <float>,
  "context_precision": <float>,
  "reasoning": "<giải thích ngắn gọn lý do cho điểm>"
}}
"""


def _clamp_score(val: Any) -> Optional[float]:
    """Chuyển đổi và kẹp điểm về đoạn [0.0, 1.0]; trả về None nếu không phải số hợp lệ."""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if np.isnan(num) or np.isinf(num):
        return None
    return max(0.0, min(1.0, num))


class LegalLLMJudge:
    """Bộ chấm điểm LLM-as-a-Judge có cơ chế kiểm soát lỗi minh bạch."""

    def __init__(self, timeout: float = 30.0):
        eval_base = (
            getattr(config, "EVAL_API_BASE", None)
            or os.getenv("EVAL_API_BASE")
            or getattr(config, "PRIMARY_LLM_API_BASE", "https://openrouter.ai/api/v1")
        )
        eval_key = (
            getattr(config, "EVAL_API_KEY", None)
            or os.getenv("EVAL_API_KEY")
            or getattr(config, "PRIMARY_LLM_API_KEY", "")
        )
        self.model = (
            getattr(config, "EVAL_MODEL", None)
            or os.getenv("EVAL_MODEL")
            or getattr(config, "PRIMARY_LLM_MODEL", "gpt-4o")
        )

        self.client = OpenAI(
            base_url=eval_base,
            api_key=eval_key or "dummy_key",
            timeout=timeout,
        )

    def evaluate_sample(self, query: str, contexts: List[str], answer: str) -> Dict[str, Any]:
        """Chấm một mẫu `(query, contexts, answer)` và trả về 3 điểm cùng cờ `judge_failed`."""
        context_str = "\n---\n".join(contexts) if contexts else "Không có ngữ cảnh."
        prompt = JUDGE_PROMPT_TEMPLATE.format(query=query, contexts=context_str, answer=answer)

        raw_content = ""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            raw_content = (resp.choices[0].message.content or "").strip()

            cleaned = raw_content
            if "```" in cleaned:
                match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
                if match:
                    cleaned = match.group(1).strip()

            parsed = json.loads(cleaned)
            f_val = _clamp_score(parsed.get("faithfulness"))
            r_val = _clamp_score(parsed.get("answer_relevance"))
            p_val = _clamp_score(parsed.get("context_precision"))
            if f_val is not None and r_val is not None and p_val is not None:
                return {
                    "faithfulness": f_val,
                    "answer_relevance": r_val,
                    "context_precision": p_val,
                    "reasoning": str(parsed.get("reasoning") or ""),
                    "judge_failed": False,
                }
            raise ValueError("JSON thiếu trường điểm hợp lệ.")
        except Exception as exc:
            logger.warning("LLM Judge gặp lỗi (%s); thử bóc tách regex từ phản hồi.", exc)
            if raw_content:
                f_m = re.search(r'"faithfulness"\s*:\s*(\d+(?:\.\d+)?)', raw_content)
                r_m = re.search(r'"answer_relevance"\s*:\s*(\d+(?:\.\d+)?)', raw_content)
                p_m = re.search(r'"context_precision"\s*:\s*(\d+(?:\.\d+)?)', raw_content)
                if f_m and r_m and p_m:
                    f_val = _clamp_score(f_m.group(1))
                    r_val = _clamp_score(r_m.group(1))
                    p_val = _clamp_score(p_m.group(1))
                    if f_val is not None and r_val is not None and p_val is not None:
                        return {
                            "faithfulness": f_val,
                            "answer_relevance": r_val,
                            "context_precision": p_val,
                            "reasoning": "Parsed by regex fallback",
                            "judge_failed": False,
                        }

            # Không tự chèn điểm 0.50 giả tạo khi gọi API / phân tích JSON thất bại.
            return {
                "faithfulness": None,
                "answer_relevance": None,
                "context_precision": None,
                "reasoning": f"Lỗi thẩm định LLM Judge: {exc}",
                "judge_failed": True,
            }

    def evaluate_benchmark_results(
        self,
        rag_outputs: List[Dict[str, Any]],
        output_csv: Path | str = BENCHMARK_RESULTS_DIR / "rq4_llm_judge_sample_details.csv",
    ) -> Dict[str, Any]:
        """Chấm lần lượt toàn bộ tập kết quả RAG, ghi CSV chi tiết và trả bảng tổng hợp sạch."""
        out_file = Path(output_csv)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        rows: List[Dict[str, Any]] = []
        faith_list: List[float] = []
        rel_list: List[float] = []
        prec_list: List[float] = []
        failed_judge = 0

        logger.info("Bắt đầu quy trình LLM-as-a-Judge cho %d mẫu sinh câu trả lời...", len(rag_outputs))

        for idx, item in enumerate(rag_outputs, 1):
            q = str(item.get("query") or "")
            ans = str(item.get("answer") or "")
            ctxs = [
                (c.get("content", "") if isinstance(c, dict) else str(c))
                for c in item.get("retrieved_contexts", [])
            ]

            judgement = self.evaluate_sample(q, ctxs, ans)
            failed = bool(judgement.get("judge_failed"))

            if not failed:
                f_score = float(judgement["faithfulness"])
                r_score = float(judgement["answer_relevance"])
                p_score = float(judgement["context_precision"])
                faith_list.append(f_score)
                rel_list.append(r_score)
                prec_list.append(p_score)
            else:
                failed_judge += 1
                f_score = r_score = p_score = ""

            rows.append(
                {
                    "Sample_ID": idx,
                    "Query": (q[:80] + "...") if len(q) > 80 else q,
                    "Faithfulness": f_score,
                    "Answer_Relevance": r_score,
                    "Context_Precision": p_score,
                    "Judge_Failed": failed,
                    "Judge_Reasoning": judgement.get("reasoning", ""),
                }
            )

        with open(out_file, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "Sample_ID",
                    "Query",
                    "Faithfulness",
                    "Answer_Relevance",
                    "Context_Precision",
                    "Judge_Failed",
                    "Judge_Reasoning",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        summary: Dict[str, Any] = {
            "Valid_Judge_Samples": len(faith_list),
            "Failed_Judge_Samples": failed_judge,
            "Mean_Faithfulness": round(float(np.mean(faith_list)), 4) if faith_list else 0.0,
            "Mean_Answer_Relevance": round(float(np.mean(rel_list)), 4) if rel_list else 0.0,
            "Mean_Context_Precision": round(float(np.mean(prec_list)), 4) if prec_list else 0.0,
        }

        logger.info(
            "Hoàn tất LLM-as-a-Judge (%d hợp lệ, %d lỗi): Faith=%.4f | Rel=%.4f | Prec=%.4f",
            summary["Valid_Judge_Samples"],
            summary["Failed_Judge_Samples"],
            summary["Mean_Faithfulness"],
            summary["Mean_Answer_Relevance"],
            summary["Mean_Context_Precision"],
        )
        return summary
