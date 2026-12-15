"""
Bộ thẩm định chất lượng sinh câu trả lời pháp lý bằng LLM-as-a-Judge (RQ4).

Vai trò trong kiến trúc đánh giá:
- Chấm định lượng 3 tiêu chí theo chuẩn RAGAS / G-Eval: `Faithfulness` (trung thực ngữ cảnh),
  `Answer_Relevance` (đúng trọng tâm câu hỏi) và `Context_Precision` (độ hữu ích ngữ cảnh),
  kèm 3 trường giải trình tách bạch và mã lỗi `Error_Tags` (khung `E1`–`E10` hoặc `NONE`).
- Ghi đầy đủ `Query` (không cắt 80 ký tự), `Retrieved_Contexts` (bao gồm cả metadata
  `temporal_warning` từ Neo4j để giám khảo không phạt oan cảnh báo hiệu lực) và
  `Generated_Answer`, phục vụ trực tiếp cho hiệu chuẩn chấm mù bởi người thật
  (`src/eval/calibration.py`) và Phụ lục B.
- Đảm bảo tính trung thực thống kê: khi API lỗi hoặc phản hồi không phân tích được sang
  điểm hợp lệ trong [0, 1], mẫu được gắn cờ `judge_failed=True` và loại khỏi phép tính trung
  bình (kèm báo cáo rõ `Failed_Judge_Samples`), tuyệt đối không chèn điểm giả 0,50.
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

VALID_ERROR_TAGS = {"NONE", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10"}

JUDGE_PROMPT_TEMPLATE = """Bạn là chuyên gia thẩm định hệ thống hỏi đáp Pháp luật Việt Nam (Legal RAG Judge).
Nhiệm vụ của bạn là đánh giá khách quan câu trả lời của mô hình dựa trên câu hỏi và ngữ cảnh trích dẫn (bao gồm cả metadata `[Cảnh báo hiệu lực]` trích từ đồ thị Neo4j nếu có).

[DỮ LIỆU ĐÁNH GIÁ]
1. Câu hỏi (Query): {query}
2. Ngữ cảnh cung cấp (Contexts):
{contexts}
3. Câu trả lời (Answer):
{answer}

[TIÊU CHÍ ĐÁNH GIÁ]
1. Faithfulness (0.0 - 1.0): Mọi luận điểm trong câu trả lời có dựa hoàn toàn vào ngữ cảnh và metadata `[Cảnh báo hiệu lực]` đã cung cấp không? (1.0 = hoàn toàn trung thực; trừ điểm nếu bịa văn bản không có trong ngữ cảnh hoặc đọc nhầm ngày bắt đầu có hiệu lực thành ngày hết hiệu lực).
2. Answer_Relevance (0.0 - 1.0): Câu trả lời có giải quyết trực tiếp, cô đọng và đầy đủ trọng tâm câu hỏi không? (1.0 = đúng trọng tâm tuyệt đối).
3. Context_Precision (0.0 - 1.0): Tỷ lệ các đoạn ngữ cảnh thực sự hữu ích để trả lời câu hỏi (1.0 = toàn bộ đoạn ngữ cảnh đều có giá trị).

[MÃ LỖI PHÁP LÝ — CHỌN "NONE" HOẶC TỔ HỢP TỪ E1 ĐẾN E10]
- E1: Sai cấp/thẩm quyền (TW vs Địa phương) | E2: Sai chế tài/mức phạt | E3: Sai điều/khoản chi tiết
- E4: Sai phiên bản văn bản (gốc vs sửa đổi/VBHN) | E5: Lệch lĩnh vực do trùng từ khóa | E6: Sai loại văn bản
- E7: Sai mốc thời gian hiệu lực / đọc nhầm ngày hiệu lực | E8: Sai loại yêu cầu | E9: Thiếu chi tiết / cắt cụt
- E10: Không truy hồi được căn cứ liên quan

Trả về kết quả DUY NHẤT dưới định dạng JSON hợp lệ sau (không thêm lời dẫn, mỗi lý do viết tối đa 2 câu ngắn gọn, tiếng Việt thống nhất):
{{
  "faithfulness": <float 0.0-1.0>,
  "faithfulness_reason": "<Nêu phần bám đúng ngữ cảnh và chi tiết suy diễn/nhầm hiệu lực nếu có>",
  "answer_relevance": <float 0.0-1.0>,
  "relevance_reason": "<Nêu mức độ trả lời đúng trọng tâm và ý còn thiếu hoặc dài dòng nếu có>",
  "context_precision": <float 0.0-1.0>,
  "precision_reason": "<Bắt buộc ghi rõ k/N đoạn hữu ích, nêu đoạn trúng đích và đoạn nhiễu>",
  "error_tags": ["NONE"]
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


def _normalize_error_tags(raw: Any) -> List[str]:
    """Chuẩn hóa danh sách mã lỗi về tập hợp lệ (`NONE` hoặc `E1`..`E10`)."""
    if isinstance(raw, str):
        parts = [p.strip().upper() for p in re.split(r"[,;\s]+", raw) if p.strip()]
    elif isinstance(raw, list):
        parts = [str(p).strip().upper() for p in raw if str(p).strip()]
    else:
        parts = []
    cleaned = [p for p in parts if p in VALID_ERROR_TAGS]
    if not cleaned:
        return ["NONE"]
    if len(cleaned) > 1 and "NONE" in cleaned:
        cleaned = [p for p in cleaned if p != "NONE"]
    return list(dict.fromkeys(cleaned))


def _format_context_item(ctx: Any, idx: int) -> str:
    """Định dạng 1 đoạn ngữ cảnh kèm metadata hiệu lực Neo4j để gửi đầy đủ cho giám khảo."""
    if isinstance(ctx, dict):
        dn = str(ctx.get("doc_number") or "").strip()
        hp = str(ctx.get("hierarchy_path") or ctx.get("article") or "").strip()
        warn = str(ctx.get("temporal_warning") or "").strip()
        bridge = str(ctx.get("bridge_seed_doc") or "").strip()
        body = str(ctx.get("content") or ctx.get("text") or "").strip()
        header = f"[Đoạn {idx}]" + (f" Văn bản: {dn}" if dn else "")
        if hp:
            header += f" | Vị trí: {hp}"
        if bridge:
            rel = str(ctx.get("bridge_rel_type") or "LIÊN_KẾT").strip()
            header += f" | [Cầu nối đồ thị]: {rel} từ {bridge}"
        if warn:
            header += f" | [Cảnh báo hiệu lực Neo4j]: {warn}"
        return f"{header}\n{body}"
    return f"[Đoạn {idx}]\n{str(ctx).strip()}"


def _serialize_context_item(ctx: Any, idx: int) -> Dict[str, Any]:
    """Chuyển 1 đoạn ngữ cảnh sang bản ghi JSON có cấu trúc sạch để lưu minh chứng."""
    if isinstance(ctx, dict):
        return {
            "index": idx,
            "doc_number": str(ctx.get("doc_number") or "").strip(),
            "doc_id": str(ctx.get("doc_id") or "").strip(),
            "hierarchy_path": str(ctx.get("hierarchy_path") or ctx.get("article") or "").strip(),
            "effective_date": str(ctx.get("effective_date") or "").strip(),
            "temporal_warning": str(ctx.get("temporal_warning") or "").strip(),
            "bridge_seed_doc": str(ctx.get("bridge_seed_doc") or "").strip(),
            "bridge_rel_type": str(ctx.get("bridge_rel_type") or "").strip(),
            "content": str(ctx.get("content") or ctx.get("text") or "").strip(),
        }
    return {
        "index": idx,
        "doc_number": "",
        "doc_id": "",
        "hierarchy_path": "",
        "effective_date": "",
        "temporal_warning": "",
        "bridge_seed_doc": "",
        "bridge_rel_type": "",
        "content": str(ctx).strip(),
    }


def _compose_unified_reasoning(f_r: str, r_r: str, p_r: str, tags: List[str]) -> str:
    """Ghép 3 lý do tách bạch và mã lỗi thành 1 chuỗi tổng hợp theo khuôn cố định."""
    tag_str = ", ".join(tags) if tags else "NONE"
    return f"[Faithfulness] {f_r} | [Relevance] {r_r} | [Precision] {p_r} | [Lỗi] {tag_str}"


class LegalLLMJudge:
    """Bộ chấm điểm LLM-as-a-Judge cấu trúc 7 trường JSON có kiểm soát lỗi minh bạch."""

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
            timeout=float(timeout),
        )

    def _parse_judge_payload(self, raw_content: str) -> Dict[str, Any]:
        """Phân tích JSON 7 trường (có hỗ trợ tương thích ngược nếu mô hình chỉ trả `reasoning`)."""
        cleaned = raw_content.strip()
        if "```" in cleaned:
            match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
            if match:
                cleaned = match.group(1).strip()

        parsed = json.loads(cleaned)
        f_val = _clamp_score(parsed.get("faithfulness"))
        r_val = _clamp_score(parsed.get("answer_relevance"))
        p_val = _clamp_score(parsed.get("context_precision"))
        if f_val is None or r_val is None or p_val is None:
            raise ValueError("JSON thiếu trường điểm hợp lệ.")

        legacy_reason = str(parsed.get("reasoning") or "").strip()
        f_reason = str(parsed.get("faithfulness_reason") or legacy_reason).strip()
        r_reason = str(parsed.get("relevance_reason") or "").strip()
        p_reason = str(parsed.get("precision_reason") or "").strip()
        error_tags = _normalize_error_tags(parsed.get("error_tags"))

        unified = (
            _compose_unified_reasoning(f_reason, r_reason, p_reason, error_tags)
            if (r_reason or p_reason)
            else legacy_reason
        )
        return {
            "faithfulness": f_val,
            "answer_relevance": r_val,
            "context_precision": p_val,
            "faithfulness_reason": f_reason,
            "relevance_reason": r_reason,
            "precision_reason": p_reason,
            "error_tags": error_tags,
            "reasoning": unified,
            "judge_failed": False,
        }

    def evaluate_sample(self, query: str, contexts: List[Any], answer: str) -> Dict[str, Any]:
        """Chấm một mẫu `(query, contexts, answer)` và trả về 7 trường chuẩn cùng cờ `judge_failed`."""
        formatted = [_format_context_item(c, i) for i, c in enumerate(contexts or [], 1)]
        context_str = "\n---\n".join(formatted) if formatted else "Không có ngữ cảnh."
        prompt = JUDGE_PROMPT_TEMPLATE.format(query=query, contexts=context_str, answer=answer)

        raw_content = ""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            raw_content = (resp.choices[0].message.content or "").strip()
            return self._parse_judge_payload(raw_content)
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
                            "faithfulness_reason": "",
                            "relevance_reason": "",
                            "precision_reason": "",
                            "error_tags": ["NONE"],
                            "reasoning": "Parsed by regex fallback",
                            "judge_failed": False,
                        }

            # Không tự chèn điểm 0.50 giả tạo khi gọi API / phân tích JSON thất bại.
            return {
                "faithfulness": None,
                "answer_relevance": None,
                "context_precision": None,
                "faithfulness_reason": "",
                "relevance_reason": "",
                "precision_reason": "",
                "error_tags": ["NONE"],
                "reasoning": f"Lỗi thẩm định LLM Judge: {exc}",
                "judge_failed": True,
            }

    def evaluate_benchmark_results(
        self,
        rag_outputs: List[Dict[str, Any]],
        output_csv: Path | str = BENCHMARK_RESULTS_DIR / "rq4_llm_judge_sample_details.csv",
        output_json: Optional[Path | str] = None,
        max_workers: int = 5,
    ) -> Dict[str, Any]:
        """Chấm lần lượt toàn bộ tập kết quả RAG (hỗ trợ gọi API song song), ghi song song CSV phẳng và JSON đầy đủ."""
        from concurrent.futures import ThreadPoolExecutor

        out_file = Path(output_csv)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        json_file = Path(output_json) if output_json is not None else out_file.with_suffix(".json")
        json_file.parent.mkdir(parents=True, exist_ok=True)

        rows: List[Dict[str, Any]] = []
        json_samples: List[Dict[str, Any]] = []
        faith_list: List[float] = []
        rel_list: List[float] = []
        prec_list: List[float] = []
        failed_judge = 0

        logger.info("Bắt đầu quy trình LLM-as-a-Judge cho %d mẫu sinh câu trả lời (workers=%d)...", len(rag_outputs), max_workers)

        def _eval_one(item: Dict[str, Any]) -> Dict[str, Any]:
            q_i = str(item.get("query") or "")
            ans_i = str(item.get("answer") or "")
            ctxs_i = list(item.get("retrieved_contexts") or [])
            return self.evaluate_sample(q_i, ctxs_i, ans_i)

        workers = max(1, min(int(max_workers), max(1, len(rag_outputs))))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                judgements = list(pool.map(_eval_one, rag_outputs))
        else:
            judgements = [_eval_one(it) for it in rag_outputs]

        for idx, (item, judgement) in enumerate(zip(rag_outputs, judgements), 1):
            q = str(item.get("query") or "")
            ans = str(item.get("answer") or "")
            qid = str(item.get("qid") or item.get("id") or idx)
            dataset = str(item.get("dataset") or "").strip()
            drift_status = str(item.get("drift_status") or item.get("nhan_drift") or "").strip()
            model_used = str(item.get("model_used") or "").strip()
            attr_score = item.get("attribution_score", "")
            gen_failed = bool(item.get("generation_failed", False))
            raw_ctxs = list(item.get("retrieved_contexts") or [])
            formatted_ctxs = "\n---\n".join(_format_context_item(c, i) for i, c in enumerate(raw_ctxs, 1))
            structured_ctxs = [_serialize_context_item(c, i) for i, c in enumerate(raw_ctxs, 1)]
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

            err_tags = list(judgement.get("error_tags") or ["NONE"])
            rows.append(
                {
                    "Sample_ID": idx,
                    "QID": qid,
                    "Dataset": dataset,
                    "Drift_Status": drift_status,
                    "Query": q,
                    "Retrieved_Contexts": formatted_ctxs,
                    "Generated_Answer": ans,
                    "Model_Used": model_used,
                    "Attribution_Score": attr_score,
                    "Faithfulness": f_score,
                    "Answer_Relevance": r_score,
                    "Context_Precision": p_score,
                    "Faithfulness_Reason": judgement.get("faithfulness_reason", ""),
                    "Relevance_Reason": judgement.get("relevance_reason", ""),
                    "Precision_Reason": judgement.get("precision_reason", ""),
                    "Error_Tags": ";".join(err_tags),
                    "Judge_Failed": failed,
                    "Judge_Reasoning": judgement.get("reasoning", ""),
                }
            )
            json_samples.append(
                {
                    "sample_id": idx,
                    "qid": qid,
                    "dataset": dataset,
                    "drift_status": drift_status,
                    "query": q,
                    "retrieved_contexts": structured_ctxs,
                    "generated_answer": ans,
                    "model_used": model_used,
                    "attribution_score": attr_score,
                    "generation_failed": gen_failed,
                    "judge_failed": failed,
                    "judge": {
                        "faithfulness": None if failed else f_score,
                        "faithfulness_reason": judgement.get("faithfulness_reason", ""),
                        "answer_relevance": None if failed else r_score,
                        "relevance_reason": judgement.get("relevance_reason", ""),
                        "context_precision": None if failed else p_score,
                        "precision_reason": judgement.get("precision_reason", ""),
                        "error_tags": err_tags,
                    },
                    "unified_reasoning": judgement.get("reasoning", ""),
                }
            )

        fieldnames = [
            "Sample_ID",
            "QID",
            "Dataset",
            "Drift_Status",
            "Query",
            "Retrieved_Contexts",
            "Generated_Answer",
            "Model_Used",
            "Attribution_Score",
            "Faithfulness",
            "Answer_Relevance",
            "Context_Precision",
            "Faithfulness_Reason",
            "Relevance_Reason",
            "Precision_Reason",
            "Error_Tags",
            "Judge_Failed",
            "Judge_Reasoning",
        ]
        with open(out_file, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        summary: Dict[str, Any] = {
            "Valid_Judge_Samples": len(faith_list),
            "Failed_Judge_Samples": failed_judge,
            "Mean_Faithfulness": round(float(np.mean(faith_list)), 4) if faith_list else 0.0,
            "Mean_Answer_Relevance": round(float(np.mean(rel_list)), 4) if rel_list else 0.0,
            "Mean_Context_Precision": round(float(np.mean(prec_list)), 4) if prec_list else 0.0,
        }

        json_payload = {
            "schema_version": "rq4_llm_judge_v2",
            "judge_model": str(getattr(self, "model", "")),
            "summary": summary,
            "samples": json_samples,
        }
        with open(json_file, "w", encoding="utf-8") as jf:
            json.dump(json_payload, jf, ensure_ascii=False, indent=2)

        logger.info(
            "Hoàn tất LLM-as-a-Judge (%d hợp lệ, %d lỗi): Faith=%.4f | Rel=%.4f | Prec=%.4f | JSON=%s",
            summary["Valid_Judge_Samples"],
            summary["Failed_Judge_Samples"],
            summary["Mean_Faithfulness"],
            summary["Mean_Answer_Relevance"],
            summary["Mean_Context_Precision"],
            json_file.name,
        )
        return summary
