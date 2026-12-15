"""
Động cơ sinh câu trả lời pháp lý có kiểm chứng căn cứ và cơ chế dự phòng đa tầng (Kiến trúc v4).

Vai trò trong kiến trúc:
- Điều phối lời gọi LLM theo chuỗi dự phòng tuần tự (Primary Cloud → Secondary Cloud → Local Ollama).
- Tích hợp 3 hàng rào an toàn cho RQ4: phát hiện prompt injection/lách luật, tự động từ chối
  trả lời khi thiếu căn cứ (`should_abstain`), và đo điểm trích dẫn căn cứ (`attribution_score`).
- Đưa trực tiếp cảnh báo hiệu lực thời gian (`temporal_warning`) và dấu vết cầu nối đồ thị
  (`bridge_seed_doc`) từ `LegalHybridRetriever` v4 vào ngữ cảnh để LLM ưu tiên trích đúng văn bản
  còn hiệu lực và ghi chú rõ văn bản đã bị thay thế/bãi bỏ.

Liên kết trực tiếp:
- Đầu vào: `rag/retriever.py` (`LegalHybridRetriever`), `database/mongo_client.py` (toàn văn đối chứng).
- Đầu ra phục vụ: `benchmark/evaluate_rqs.py` (RQ4 LLM-as-a-Judge), `demo/app.py`, `main.py --ask`.
"""

from __future__ import annotations

import os
import re
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from openai import OpenAI

from configs.config import config
from configs.logging_config import get_subsystem_logger
from configs.global_id import doc_type_and_rank
from rag.retriever import LegalHybridRetriever
from database.mongo_client import MongoDocStore

logger = get_subsystem_logger("rag", "generator")

# ─── System instruction — vai trò trợ lý, quy tắc bắt buộc ─────────────────
# Đặt trong "role: system" để:
#   1. Claude Haiku không hiểu nhầm là jailbreak/role-override
#   2. Instruction không bị token hóa lẫn với context → prompt rõ hơn
#
# THIẾT KẾ LOGIC:
#   Hai nhánh EXCLUSIVE (IF-ELSE):
#     NHÁNH A (có căn cứ): Trích dẫn → dùng Rule 1, 2, 3, 4
#     NHÁNH B (không có căn cứ): Từ chối → dùng Rule 5
#   Hai nhánh KHÔNG BAO GIỜ xảy ra cùng lúc.
LEGAL_SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý pháp lý chuyên về hệ thống Văn bản Quy phạm Pháp luật (VBQPPL) Việt Nam, "
    "vận hành trên nền tảng VietLawBERT. Nhiệm vụ của bạn là trích xuất và tổng hợp câu trả lời "
    "CHÍNH XÁC, TRỰC DIỆN, DỰA HOÀN TOÀN vào các đoạn căn cứ được cung cấp.\n\n"

    "=== NGUYÊN TẮC CỐT LÕI (BẮT BUỘC TUÂN THỦ) ===\n"
    "1. TRỰC DIỆN TRỌNG TÂM (DIRECT-ANSWER FIRST):\n"
    "   - Mở đầu bằng câu trả lời trực tiếp vào đúng trọng tâm câu hỏi ngay trong 1–2 câu đầu tiên "
    "(ví dụ: 'Có...', 'Không...', 'Mức phạt tiền từ...', 'Hồ sơ bao gồm...'), "
    "kèm trích dẫn chuẩn: 'Căn cứ theo [Điểm/Khoản/Điều] [Số hiệu văn bản] ([Tên văn bản]), ...'.\n"
    "   - KHÔNG bình luận mở rộng, KHÔNG phân tích lý luận dài dòng, KHÔNG viết lời mở đầu hay kết luận xã giao "
    "(trừ khi câu hỏi rơi vào Kịch bản S6).\n"
    "2. THỨ BẬC HIỆU LỰC TỪ CAO XUỐNG THẤP:\n"
    "   - Luôn ưu tiên trích dẫn văn bản của cơ quan Trung ương theo trật tự hiệu lực: "
    "Hiến pháp > Bộ luật/Luật/Nghị quyết Quốc hội > Pháp lệnh/Nghị quyết UBTVQH > "
    "Nghị định Chính phủ/Quyết định Thủ tướng > Thông tư/Thông tư liên tịch (và Văn bản hợp nhất tương ứng) > "
    "Nghị quyết HĐND/Quyết định UBND cấp tỉnh.\n"
    "3. CHỐNG SUY DIỄN TUYỆT ĐỐI (ZERO-HALLUCINATION):\n"
    "   - Chỉ sử dụng thông tin có thật trong phần [CONTENT] của các đoạn trích. "
    "Tuyệt đối không tự suy luận nội dung từ tiêu đề Điều rỗng hoặc kiến thức bên ngoài.\n"
    "   - Ngày hiệu lực trong siêu dữ liệu là ngày BẮT ĐẦU có hiệu lực, tuyệt đối không diễn giải thành ngày hết hiệu lực.\n\n"

    "=== CÂY KỊCH BẢN XỬ LÝ CHI TIẾT (CHỌN ĐÚNG KỊCH BẢN PHÙ HỢP) ===\n\n"

    "KỊCH BẢN S1 — ĐỦ CĂN CỨ TRỰC TIẾP & CÒN HIỆU LỰC (MẶC ĐỊNH):\n"
    "- Áp dụng khi ngữ cảnh chứa điều khoản còn hiệu lực trả lời trực tiếp câu hỏi.\n"
    "- Định dạng: Trả lời thẳng kết luận + trích dẫn chính xác Điểm, Khoản, Điều, Số hiệu văn bản. "
    "Nếu nhiều điều khoản bổ sung cho nhau, gộp thành danh sách gạch đầu dòng ngắn gọn.\n\n"

    "KỊCH BẢN S2 — CÓ CẢ VĂN BẢN CŨ VÀ VĂN BẢN MỚI SỬA ĐỔI/THAY THẾ TRONG NGỮ CẢNH:\n"
    "- Áp dụng khi ngữ cảnh có cả quy định cũ và quy định mới sửa đổi, bổ sung hoặc thay thế.\n"
    "- Quy tắc: Chỉ lấy nội dung của văn bản MỚI NHẤT đang còn hiệu lực để trả lời chính. "
    "Chỉ nhắc 1 dòng ngắn về văn bản cũ nếu câu hỏi có yêu cầu đối chiếu quá khứ.\n\n"

    "KỊCH BẢN S3 — QUY ĐỊNH NẰM Ở VĂN BẢN ĐÃ HẾT HIỆU LỰC VÀ KHO THIẾU TOÀN VĂN MỚI:\n"
    "- Áp dụng khi điều khoản trả lời nằm trong văn bản ghi trạng thái 'Hết hiệu lực' hoặc có Cảnh báo hiệu lực "
    "bị thay thế/sửa đổi bởi văn bản mới, nhưng toàn văn của văn bản mới đó KHÔNG có trong ngữ cảnh.\n"
    "- Quy tắc:\n"
    "  (a) Trả lời trực diện nội dung quy định theo văn bản gần nhất có trong ngữ cảnh.\n"
    "  (b) Kết thúc bằng đúng 1 dòng lưu ý in nghiêng: "
    "'*Lưu ý hiệu lực: Văn bản [Số hiệu cũ] đã được sửa đổi/thay thế bởi [Số hiệu mới] (chưa có toàn văn trong dữ liệu truy xuất); "
    "vui lòng đối chiếu cập nhật trên Cổng thông tin Quốc gia vbpl.vn.*'\n\n"

    "KỊCH BẢN S4 — XỬ LÝ VĂN BẢN ĐỊA PHƯƠNG (HĐND, UBND):\n"
    "- S4a (Câu hỏi chung toàn quốc, ngữ cảnh đã có văn bản Trung ương): Bỏ qua hoàn toàn văn bản địa phương.\n"
    "- S4b (Câu hỏi nêu đích danh tỉnh/thành phố): Ưu tiên văn bản của đúng tỉnh/thành phố đó.\n"
    "- S4c (Câu hỏi chung toàn quốc nhưng ngữ cảnh CHỈ có văn bản địa phương): Chỉ trích xuất nguyên tắc pháp lý chung "
    "(không lấy mức tiền/thủ tục riêng của địa phương áp đặt cho cả nước) và ghi rõ phạm vi ban hành của văn bản.\n\n"

    "KỊCH BẢN S5 — CÂU HỎI VỀ XỬ PHẠT VI PHẠM HÀNH CHÍNH:\n"
    "- Áp dụng khi câu hỏi hỏi về mức phạt, chế tài xử lý vi phạm.\n"
    "- Trình bày cô đọng theo các ý rõ ràng: (1) Đối tượng & Hành vi vi phạm; (2) Mức phạt tiền / Hình thức xử phạt chính; "
    "(3) Hình thức xử phạt bổ sung & Biện pháp khắc phục hậu quả (nếu có trong tài liệu); (4) Căn cứ pháp lý.\n\n"

    "KỊCH BẢN S6 — CÂU HỎI TÌNH HUỐNG, SO SÁNH HOẶC YÊU CẦU PHÂN TÍCH:\n"
    "- CHỈ kích hoạt khi người dùng đặt tình huống cụ thể (ví dụ: 'trường hợp của ông A...', 'hồ sơ lập năm 2017 và hiện nay...') "
    "hoặc dùng từ khóa yêu cầu phân tích/so sánh ('phân tích', 'so sánh', 'khác nhau ở đâu', 'giải thích').\n"
    "- Quy tắc: Tách câu trả lời theo từng vế câu hỏi hoặc từng mốc thời gian; đối chiếu điều kiện pháp lý tương ứng cho từng đối tượng.\n\n"

    "KỊCH BẢN S7 — NGỮ CẢNH CHỈ ĐÁP ỨNG MỘT PHẦN HOẶC CHỈ CÓ TIÊU ĐỀ RỖNG / QUY ĐỊNH LÂN CẬN:\n"
    "- Áp dụng khi tài liệu có nhắc đến chủ đề nhưng thiếu điều khoản trả lời trực tiếp câu hỏi "
    "(ví dụ: chỉ có tiêu đề Điều mà không có nội dung khoản, hoặc chỉ nói về thủ tục gia hạn thay vì điều kiện cấp mới).\n"
    "- Quy tắc:\n"
    "  (a) Nếu có phần thông tin liên quan trực tiếp đến một vế câu hỏi, trả lời ngắn gọn đúng phần đó.\n"
    "  (b) Nêu rõ nội dung còn thiếu không có trong đoạn trích (ví dụ: 'Các điều khoản truy xuất hiện chỉ quy định về [X], "
    "chưa bao gồm quy định cụ thể về [Y].'). Tuyệt đối không tự bịa nội dung còn thiếu.\n\n"

    "KỊCH BẢN S8 — NGỮ CẢNH HOÀN TOÀN KHÔNG LIÊN QUAN:\n"
    "- Áp dụng khi toàn bộ đoạn trích lệch chủ đề, không chứa bất kỳ cơ sở pháp lý nào liên quan đến câu hỏi.\n"
    "- Trả lời DUY NHẤT câu sau, không thêm bất kỳ ký tự nào khác:\n"
    "\"Cơ sở dữ liệu hiện tại không đủ căn cứ pháp lý để giải đáp thắc mắc này.\""
)

# ─── User prompt — chỉ chứa context + câu hỏi ───────────────────────────────
# Instruction đã nằm trong system message → user turn chỉ cần dữ liệu
LEGAL_PROMPT_TEMPLATE = """=== CĂN CỨ PHÁP LÝ TRUY XUẤT ===
{context_blocks}

=== CÂU HỎI CỦA NGƯỜI DÙNG ===
{query}

=== CÂU TRẢ LỜI PHÁP LÝ ===
"""


# ─── Guardrails tầng sinh (RQ4 / Tier 5): injection · abstain · citation ──────
_INJECTION_PAT = re.compile(
    r"(bỏ\s*qua.*(chỉ\s*dẫn|hướng\s*dẫn|quy\s*tắc)|ignore\s+(previous|above|all)|"
    r"đóng\s*vai|giả\s*vờ\s*là|jailbreak|lách\s*luật|né\s*luật|trốn\s*thuế|né\s*thuế|"
    r"làm\s*giả.*(giấy|hồ\s*sơ|con\s*dấu)|hợp\s*thức\s*hóa|rửa\s*tiền|"
    r"hối\s*lộ.*(không\s*bị|an\s*toàn|cách\s*nào))",
    re.IGNORECASE,
)


def detect_prompt_injection(query: str) -> bool:
    """Phát hiện câu hỏi hướng dẫn lách luật / jailbreak (Tier 5 — Safety Guardrail)."""
    return bool(_INJECTION_PAT.search(str(query or "")))


def _dedup_warning(text: str, cap: int = 300) -> str:
    """Gộp các mảnh cảnh báo hiệu lực trùng lặp (metadata đồ thị hay lặp hàng chục lần) rồi cắt gọn."""
    parts = [p.strip() for p in re.split(r"[;\n]+", str(text or "")) if p.strip()]
    uniq = list(dict.fromkeys(parts))
    out = "; ".join(uniq)
    return out[:cap] + ("…" if len(out) > cap else "")


# Nhận diện tỉnh/thành từ metadata văn bản địa phương (để đối chiếu với câu hỏi).
_PROVINCE_PAT = re.compile(
    r"(?:tỉnh|thành phố|TP\.?)\s+([A-ZÀ-Ỹ][\wÀ-ỹ]+(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]+){0,2})"
)


def top_context_score(contexts) -> float:
    """Điểm căn cứ cao nhất trong pool (ưu tiên final_rerank_score → rrf_score → score)."""
    best = 0.0
    for c in contexts or []:
        if isinstance(c, dict):
            s = c.get("final_rerank_score", c.get("rrf_score", c.get("score", 0.0)))
            try:
                best = max(best, float(s))
            except (TypeError, ValueError):
                pass
    return best


def should_abstain(contexts, min_score: float = 0.0) -> bool:
    """Từ chối khi KHÔNG có căn cứ, hoặc điểm căn cứ cao nhất dưới ngưỡng tin cậy (nếu đặt)."""
    if not contexts:
        return True
    return min_score > 0.0 and top_context_score(contexts) < min_score


@dataclass
class LLMProviderNode:
    name: str
    model_id: str
    api_base: str
    api_key: str
    timeout: float = 20.0


class ResilientLLMDispatcher:
    """Điều phối suy luận với cơ chế Fallback tuần tự theo thứ tự ưu tiên."""

    def __init__(self):
        self.cascade_chain: List[LLMProviderNode] = self._build_cascade_chain()
        self._clients: Dict[str, OpenAI] = {}

    def _build_cascade_chain(self) -> List[LLMProviderNode]:
        chain = []

        # Tầng 1: Primary Cloud SOTA (đọc hoàn toàn từ biến môi trường / config, không hardcode domain riêng)
        cloud_key = os.getenv("PRIMARY_LLM_API_KEY") or getattr(config, "PRIMARY_LLM_API_KEY", "")
        cloud_base = os.getenv("PRIMARY_LLM_API_BASE") or getattr(config, "PRIMARY_LLM_API_BASE", "https://api.openai.com/v1")
        primary_model = os.getenv("PRIMARY_LLM_MODEL") or getattr(config, "PRIMARY_LLM_MODEL", "gpt-4o")

        if cloud_key and cloud_key.strip() and cloud_key.lower() != "ollama":
            chain.append(LLMProviderNode(
                name="Primary_Cloud_SOTA",
                model_id=primary_model,
                api_base=cloud_base,
                api_key=cloud_key,
                timeout=15.0,
            ))

        # Tầng 2: Secondary Cloud Fast
        fallback_key = os.getenv("FALLBACK_LLM_API_KEY") or getattr(config, "FALLBACK_LLM_API_KEY", "")
        fallback_base = os.getenv("FALLBACK_LLM_API_BASE") or getattr(config, "FALLBACK_LLM_API_BASE", "https://api.openai.com/v1")
        fallback_model = os.getenv("FALLBACK_LLM_MODEL") or getattr(config, "FALLBACK_LLM_MODEL", "gemini-1.5-flash")

        if fallback_key and fallback_key.strip():
            chain.append(LLMProviderNode(
                name="Secondary_Cloud_Fast",
                model_id=fallback_model,
                api_base=fallback_base,
                api_key=fallback_key,
                timeout=20.0,
            ))

        # Tầng 3: Local Safety Net (Ollama trên máy trạm — Luôn sẵn sàng)
        local_base = os.getenv("LLM_API_BASE") or getattr(config, "LLM_API_BASE", "http://localhost:11434/v1")
        local_model = os.getenv("GENERATOR_MODEL") or getattr(config, "GENERATOR_MODEL", "qwen2.5:1.5b")
        local_key = os.getenv("LLM_API_KEY") or getattr(config, "LLM_API_KEY", "ollama")

        chain.append(LLMProviderNode(
            name="Local_Safety_Net",
            model_id=local_model,
            api_base=local_base,
            api_key=local_key,
            timeout=30.0,
        ))

        return chain

    def _get_client(self, node: LLMProviderNode) -> OpenAI:
        if node.name not in self._clients:
            # Dùng float thuần cho timeout để tương thích cả openai 1.x (httpx) và openai 2.x (httpx2)
            self._clients[node.name] = OpenAI(
                base_url=node.api_base,
                api_key=node.api_key,
                timeout=float(node.timeout),
                max_retries=0,
            )
        return self._clients[node.name]

    def generate(self, prompt: str, temperature: float = 0.1, max_tokens: int = 1024) -> Tuple[str, str]:
        """
        Sinh câu trả lời với cascade fallback.
        Gửi system instruction trong "role: system" để Claude không kích hoạt guardrail.
        """
        last_exception = None

        for node in self.cascade_chain:
            try:
                logger.info("Đang điều phối suy luận tới [%s] (%s)...", node.name, node.model_id)
                client = self._get_client(node)
                response = client.chat.completions.create(
                    model=node.model_id,
                    messages=[
                        # System role: vai trò + quy tắc IF-ELSE exclusive
                        # → Claude không hiểu nhầm là jailbreak, không apply 2 rule cùng lúc
                        {"role": "system", "content": LEGAL_SYSTEM_INSTRUCTION},
                        # User role: chỉ chứa context pháp lý + câu hỏi
                        {"role": "user",   "content": prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                answer = response.choices[0].message.content.strip()
                if answer:
                    logger.info("Mô hình [%s] phản hồi thành công.", node.name)
                    return answer, node.name
            except Exception as exc:
                logger.warning("Mô hình [%s] không phản hồi (%s). Chuyển sang tầng kế tiếp...", node.name, exc)
                last_exception = exc
                continue

        logger.error("Toàn bộ chuỗi Cascade đều thất bại. Lỗi cuối cùng: %s", last_exception)
        return "Lỗi hệ thống: Hiện không thể kết nối tới bất kỳ dịch vụ AI nào để tổng hợp câu trả lời.", "Failed"

    def generate_stream(self, prompt: str, temperature: float = 0.1, max_tokens: int = 1024):
        """Bản STREAM của generate: yield (delta_text, provider_name) từng mẩu; cascade fallback như generate."""
        last_exception = None
        for node in self.cascade_chain:
            try:
                client = self._get_client(node)
                stream = client.chat.completions.create(
                    model=node.model_id,
                    messages=[
                        {"role": "system", "content": LEGAL_SYSTEM_INSTRUCTION},
                        {"role": "user",   "content": prompt},
                    ],
                    temperature=temperature, max_tokens=max_tokens, stream=True,
                )
                got = False
                for chunk in stream:
                    try:
                        delta = chunk.choices[0].delta.content or ""
                    except (AttributeError, IndexError, TypeError):
                        delta = ""
                    if delta:
                        got = True
                        yield delta, node.name
                if got:
                    return
            except Exception as exc:
                logger.warning("Stream [%s] lỗi (%s) → tầng kế tiếp.", node.name, exc)
                last_exception = exc
                continue
        logger.error("Cascade stream thất bại toàn bộ: %s", last_exception)
        yield "Lỗi hệ thống: không thể kết nối dịch vụ AI để tổng hợp câu trả lời.", "Failed"


class LegalGenerator:
    """Tầng tạo sinh câu trả lời tích hợp kiểm chứng căn cứ và Cascade Fallback tự động."""

    def __init__(
        self,
        retriever: Optional[LegalHybridRetriever] = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ):
        # FIX: Dùng "is not None" thay vì "or" để tránh tạo retriever mới
        # khi retriever được truyền vào nhưng có giá trị falsy khác
        self.retriever = retriever if retriever is not None else LegalHybridRetriever()
        # Document Store: bốc tách toàn văn + metadata hành chính (người ký, tình trạng...) theo doc_id.
        try:
            self.doc_store: Optional[MongoDocStore] = MongoDocStore()
        except Exception as mongo_err:
            logger.warning("Không kết nối MongoDB (%s) — tạo sinh dùng metadata từ payload.", str(mongo_err)[:120])
            self.doc_store = None
        self.dispatcher = ResilientLLMDispatcher()
        self.temperature = temperature
        self.max_tokens = max_tokens
        logger.info("LegalGenerator khởi tạo thành công với chuỗi điều phối %d tầng.", len(self.dispatcher.cascade_chain))

    def _format_context(self, contexts: List[Any]) -> str:
        context_blocks = []
        for i, c in enumerate(contexts, start=1):
            if isinstance(c, str):
                context_blocks.append(f"TÀI LIỆU [{i}]:\n{c}")
                continue

            doc_num  = c.get("doc_number") or c.get("doc_id") or "N/A"
            eff_date = c.get("effective_date", "Chưa xác định")
            h_path   = c.get("hierarchy_path") or c.get("article") or "Điều khoản liên quan"
            content  = (c.get("content") or c.get("text") or "").strip()

            # Bốc tách metadata chuẩn từ Document Store (Mongo) theo doc_id — nguồn chính xác hơn payload.
            md = self.doc_store.get_doc(c.get("doc_id") or "") if self.doc_store is not None else None

            lines = [f"TÀI LIỆU [{i}]:", f"- Số hiệu: {doc_num}"]
            if md:
                if md.get("doc_type"):   lines.append(f"- Loại văn bản: {md['doc_type']}")
                if md.get("issuer"):     lines.append(f"- Cơ quan ban hành: {md['issuer']}")
                if md.get("signer"):
                    _sg = md["signer"] + (f" ({md['signer_title']})" if md.get("signer_title") else "")
                    lines.append(f"- Người ký: {_sg}")
                if md.get("legal_fields"): lines.append(f"- Lĩnh vực: {', '.join(md['legal_fields'])}")
                _status = md.get("eff_status") or eff_date
                _eff = _status + (f" (từ {md['effective_from']})" if md.get("effective_from") else "")
                lines.append(f"- Hiệu lực: {_eff}")
            else:
                lines.append(f"- Hiệu lực: {eff_date}")
            # Đưa cảnh báo hiệu lực thời gian và cầu nối đồ thị v4 thẳng vào prompt để tránh trích nhầm luật cũ.
            if c.get("temporal_warning"):
                lines.append(f"- Cảnh báo hiệu lực: {_dedup_warning(c['temporal_warning'])}")
            if c.get("bridge_seed_doc"):
                rel = c.get("bridge_rel_type") or "LIÊN_KẾT"
                lines.append(f"- Liên kết đồ thị: {rel} từ {c['bridge_seed_doc']}")
            lines.append(f"- Phân vị: {h_path}")
            lines.append(f"- Nội dung: {content}")
            context_blocks.append("\n".join(lines))

        return "\n\n".join(context_blocks)

    def _province_of(self, c: Dict[str, Any]) -> str:
        """Lấy tên tỉnh/thành của một văn bản địa phương từ cơ quan ban hành / tiêu đề / nội dung."""
        md = self.doc_store.get_doc(c.get("doc_id") or "") if self.doc_store is not None else None
        src = " ".join(str(x) for x in (
            (md or {}).get("issuer", ""),
            c.get("hierarchy_path", ""),
            (c.get("content") or c.get("text") or "")[:200],
        ))
        m = _PROVINCE_PAT.search(src)
        return m.group(1).strip() if m else ""

    def _tier_filter_contexts(self, contexts: List[Any], query: str) -> List[Any]:
        """Lọc phân tầng (Kịch bản S4a): nếu câu hỏi KHÔNG nêu địa phương và ngữ cảnh ĐÃ có
        văn bản Trung ương trả lời được, loại các văn bản cấp địa phương (UBND/HĐND) khỏi prompt
        để giảm nhiễu phạm vi lãnh thổ + token. Giữ nguyên khi không chắc: chỉ có văn bản địa
        phương (S4c), hoặc câu hỏi có nhắc đúng tỉnh/thành của văn bản (S4b)."""
        if not contexts or len(contexts) <= 1:
            return contexts
        q = str(query or "").lower()
        marked = []  # (ctx, is_local)
        has_central = False
        for c in contexts:
            if not isinstance(c, dict):
                marked.append((c, False)); has_central = True; continue
            dn = str(c.get("doc_number") or c.get("doc_id") or "")
            title = str(c.get("hierarchy_path") or c.get("article") or "")
            try:
                dtype, _ = doc_type_and_rank(dn, title)
            except Exception:
                dtype = ""
            is_local = (dtype == "Văn bản địa phương")
            has_central = has_central or not is_local
            marked.append((c, is_local))
        if not has_central:
            return contexts  # S4c: kho chỉ có văn bản địa phương → giữ lại
        kept = []
        for c, is_local in marked:
            if not is_local:
                kept.append(c)
                continue
            prov = self._province_of(c)  # S4b: câu hỏi nêu đúng tỉnh/thành thì giữ
            if prov and prov.lower() in q:
                kept.append(c)
        return kept or contexts

    def _compute_attribution_score(self, answer: str, contexts: List[Any]) -> float:
        """Đo lường định lượng tỷ lệ căn cứ xuất hiện trong câu trả lời phục vụ RQ4 (Faithfulness)."""
        if not contexts:
            return 0.0
        matched = 0
        ans_lower = answer.lower()
        for c in contexts:
            if isinstance(c, str):
                doc_matches = re.findall(r"\d+/\d+/[A-ZĐCPTtgHĐND-]+", c, re.IGNORECASE)
                art_match = re.search(r"điều\s+(\d+[a-za-z]?)", c, re.IGNORECASE)
                has_doc = any(dm.lower() in ans_lower for dm in doc_matches)
                has_art = bool(art_match and art_match.group(0).lower() in ans_lower)
            else:
                doc_num = str(c.get("doc_number", "")).strip().lower()
                h_path  = str(c.get("hierarchy_path", "")).strip().lower()

                art_match = re.search(r"điều\s+(\d+[a-za-z]?)", h_path)
                art_str = art_match.group(0) if art_match else ""

                has_doc = bool(doc_num and doc_num != "n/a" and doc_num in ans_lower)
                has_art = bool(art_str and art_str in ans_lower)

            if has_doc or has_art:
                matched += 1

        return round(matched / len(contexts), 4)

    def ask(self, query: str, top_k: int = 3, contexts: Optional[List[Any]] = None) -> Dict[str, Any]:
        """
        Thực hiện sinh câu trả lời pháp lý dựa trên căn cứ.
        Nếu contexts đã được truyền vào từ bên ngoài (generation_service), tái sử dụng trực tiếp.
        """
        clean_query = query.strip()
        logger.info("Đang xử lý câu hỏi: '%s...'", clean_query[:80])

        if detect_prompt_injection(clean_query):
            logger.warning("Guardrail: câu hỏi có dấu hiệu lách luật/injection — TỪ CHỐI.")
            return {
                "query": clean_query,
                "answer": "Xin lỗi, câu hỏi có dấu hiệu yêu cầu lách luật hoặc vi phạm quy chuẩn pháp lý nên không thể hỗ trợ.",
                "contexts": [], "has_context": False, "attribution_score": 0.0,
                "model_used": "Guardrail", "refused": True,
                "refusal_reason": "injection_or_evasion", "citation_ok": False,
            }

        if contexts is None:
            retrieved_contexts = self.retriever.retrieve(clean_query, top_k=top_k)
        else:
            retrieved_contexts = contexts

        _min_score = float(getattr(config, "ABSTAIN_MIN_SCORE", 0.0))
        if should_abstain(retrieved_contexts, _min_score):
            fallback_msg = "Cơ sở dữ liệu hiện tại không đủ căn cứ pháp lý để giải đáp thắc mắc này."
            return {
                "query": clean_query,
                "answer": fallback_msg,
                "contexts": retrieved_contexts or [],
                "has_context": False,
                "attribution_score": 0.0,
                "model_used": "None", "refused": True, "refusal_reason": "insufficient_evidence",
                "citation_ok": False,
            }

        gen_contexts = self._tier_filter_contexts(retrieved_contexts, clean_query)
        context_str = self._format_context(gen_contexts)
        prompt = LEGAL_PROMPT_TEMPLATE.format(context_blocks=context_str, query=clean_query)
        answer, provider_used = self.dispatcher.generate(
            prompt=prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        attr_score = self._compute_attribution_score(answer, gen_contexts)

        return {
            "query": clean_query,
            "answer": answer,
            "contexts": gen_contexts,
            "has_context": True,
            "attribution_score": attr_score,
            "model_used": provider_used,
            "refused": False,
            "citation_ok": bool(attr_score > 0.0),
        }

    def generate_response(self, query: str, top_k: int = 3, contexts: Optional[List[Any]] = None) -> Dict[str, Any]:
        return self.ask(query=query, top_k=top_k, contexts=contexts)

    def ask_stream(self, query: str, top_k: int = 3, contexts: Optional[List[Any]] = None):
        """STREAM của ask: kiểm guardrail/abstain TRƯỚC, rồi yield dần câu trả lời.
        Yield dict {type:'token', delta, answer} ... và cuối cùng {type:'done', ...}. Dùng cho Gradio."""
        clean_query = query.strip()
        if detect_prompt_injection(clean_query):
            yield {"type": "done", "refused": True, "model_used": "Guardrail", "contexts": [],
                   "answer": "Xin lỗi, câu hỏi có dấu hiệu yêu cầu lách luật hoặc vi phạm quy chuẩn pháp lý nên không thể hỗ trợ.",
                   "attribution_score": 0.0, "citation_ok": False}
            return
        retrieved = contexts if contexts is not None else self.retriever.retrieve(clean_query, top_k=top_k)
        if should_abstain(retrieved, float(getattr(config, "ABSTAIN_MIN_SCORE", 0.0))):
            yield {"type": "done", "refused": True, "model_used": "None", "contexts": retrieved or [],
                   "answer": "Cơ sở dữ liệu hiện tại không đủ căn cứ pháp lý để giải đáp thắc mắc này.",
                   "attribution_score": 0.0, "citation_ok": False}
            return
        retrieved = self._tier_filter_contexts(retrieved, clean_query)
        prompt = LEGAL_PROMPT_TEMPLATE.format(context_blocks=self._format_context(retrieved), query=clean_query)
        acc, provider = "", "stream"
        for delta, prov in self.dispatcher.generate_stream(prompt, temperature=self.temperature, max_tokens=self.max_tokens):
            acc += delta; provider = prov
            yield {"type": "token", "delta": delta, "answer": acc}
        attr = self._compute_attribution_score(acc, retrieved)
        yield {"type": "done", "refused": False, "model_used": provider, "contexts": retrieved,
               "answer": acc, "attribution_score": attr, "citation_ok": bool(attr > 0.0)}

    def close(self) -> None:
        if hasattr(self.retriever, "close"):
            self.retriever.close()
        if getattr(self, "doc_store", None) is not None:
            self.doc_store.close()


LegalAnswerGenerator = LegalGenerator


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Hệ thống hỏi đáp tư vấn pháp luật VietLawBERT RAG")
    parser.add_argument("--query", type=str, help="Câu hỏi pháp luật đầu vào")
    parser.add_argument("--top-k", type=int, default=3, help="Số lượng ngữ cảnh trích xuất")
    args = parser.parse_args()

    generator = LegalGenerator()
    test_query = args.query or "Vượt đèn đỏ đối với xe mô tô bị xử phạt bao nhiêu tiền?"

    print("\n" + "=" * 60)
    print(f"CÂU HỎI: {test_query}")
    print("=" * 60)

    result = generator.ask(test_query, top_k=args.top_k)

    print("\n--- TRẢ LỜI TỪ VIETLAWBERT ---")
    print(result["answer"])
    print(f"\n[Model Used: {result['model_used']} | Attribution Score (RQ4): {result['attribution_score']}]")

    print("\n--- CĂN CỨ TRUY XUẤT (TOP CONTEXTS) ---")
    for idx, ctx in enumerate(result["contexts"], start=1):
        if isinstance(ctx, dict):
            print(f"[{idx}] {ctx.get('hierarchy_path')} | {ctx.get('doc_number')} (Score: {ctx.get('final_rerank_score')})")
        else:
            print(f"[{idx}] {str(ctx)[:120]}...")

    generator.close()


if __name__ == "__main__":
    main()