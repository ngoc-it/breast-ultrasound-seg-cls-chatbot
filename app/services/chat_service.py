"""Clinical Q&A service grounded in breast ultrasound segmentation and classification.

Uses Gemini 3.5 Flash Lite as primary LLM, Gemma 4 31B as automatic fallback,
and deterministic rule-based responses if offline or without an API key.
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import httpx

from app.config import (
    BASE_DIR,
    GEMINI_API_KEY,
    GEMINI_FALLBACK_MODEL,
    GEMINI_PRIMARY_MODEL,
    KNOWLEDGE_BASE_PATH,
    KNOWLEDGE_DATA_DIR,
    SYSTEM_PROMPT_PATH,
)
from app.schemas.analysis import ChatResponse, ChatSection

logger = logging.getLogger(__name__)

GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

MEDICAL_DISCLAIMER = (
    "Lưu ý y khoa: Kết quả phân đoạn, phân loại và giải đáp chỉ mang tính hỗ trợ nghiên cứu "
    "và tham khảo lâm sàng, không thay thế chẩn đoán của bác sĩ chuyên khoa."
)

CLASS_NAME_VI = {
    "benign": "Lành tính",
    "malignant": "Ác tính",
    "normal": "Bình thường",
}

DEFAULT_SYSTEM_PROMPT = (
    "Bạn là Trợ lý Chẩn đoán Hình ảnh Tuyến vú. Hãy trả lời đúng trọng tâm câu hỏi, "
    "thuần Việt chuẩn y khoa và trả về JSON gồm answer_sections và suggested_questions."
)


def _load_text_resource(path, fallback: str = "") -> str:
    """Read UTF-8 prompt or knowledge text file so constraints can be edited without touching code."""
    try:
        if path.is_file():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                return content
    except OSError as exc:
        logger.warning("Failed to read prompt resource %s: %s", path, exc)
    return fallback


def load_knowledge_data() -> str:
    """Load and merge all UTF-8 .txt knowledge files from data/ sorted by filename."""
    chunks: List[str] = []
    if KNOWLEDGE_DATA_DIR.is_dir():
        for txt_path in sorted(KNOWLEDGE_DATA_DIR.glob("*.txt")):
            text = _load_text_resource(txt_path, "")
            if text:
                chunks.append(f"--- {txt_path.stem} ---\n{text}")
    if chunks:
        return "\n\n".join(chunks)
    return _load_text_resource(KNOWLEDGE_BASE_PATH, "")


def _extract_compact_context(analysis_context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Strip heavy base64 images and keep quantitative clinical & morphology metrics."""
    if not analysis_context:
        return {"trang_thai": "Chưa có ảnh siêu âm nào được tải lên."}

    seg = analysis_context.get("segmentation", {})
    cls_info = analysis_context.get("classification", {})
    pred_cls = cls_info.get("predicted_class")
    morph = seg.get("morphology") or {}
    return {
        "phan_doan": {
            "so_vung_nghi_ngo": seg.get("lesion_count", 0),
            "ti_le_dien_tich_phan_tram": seg.get("area_ratio_percent", 0.0),
            "hop_bao_vung_chinh": seg.get("primary_bbox"),
            "dac_trung_hinh_thai_va_am_hoc": {
                "huong_truc": morph.get("orientation_label"),
                "duong_bo": morph.get("margin_label"),
                "do_tron": morph.get("circularity"),
                "do_dac_ranh_gioi": morph.get("solidity"),
                "do_hoi_am": morph.get("echogenicity_label"),
                "cau_truc_ben_trong": morph.get("texture_label"),
                "hieu_ung_am_phia_sau": morph.get("posterior_label"),
            }
            if morph
            else None,
        },
        "phan_loai": {
            "trang_thai": cls_info.get("status"),
            "nhom_nghi_ngo": CLASS_NAME_VI.get(pred_cls, pred_cls),
            "xac_suat_cao_nhat_phan_tram": cls_info.get("confidence_percent"),
            "muc_do_nguy_co": cls_info.get("risk_level"),
        },
    }


def _parse_llm_json(raw_text: str) -> Dict[str, Any]:
    """Extract and parse JSON object from model output text."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)

    parsed = json.loads(cleaned)
    sections = parsed.get("answer_sections") or []
    if not sections:
        raise ValueError("Missing answer_sections in LLM JSON.")
    return parsed


def _call_gemini_rest(
    model_name: str,
    question: str,
    clinical_note: Optional[str],
    compact_context: Dict[str, Any],
    history: List[Dict[str, str]],
    allow_retry: bool = True,
) -> Optional[ChatResponse]:
    """Call Google Generative Language REST API for a single model."""
    api_key = GEMINI_API_KEY or os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        load_dotenv(BASE_DIR / ".env", override=True)
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    system_prompt = _load_text_resource(SYSTEM_PROMPT_PATH, DEFAULT_SYSTEM_PROMPT)
    knowledge_base = load_knowledge_data()
    recent_history = history[-6:] if history else []
    user_payload = {
        "ket_qua_phan_tich_anh": compact_context,
        "ghi_chu_lam_sang": clinical_note or "Không có",
        "lich_su_hoi_thoai_gan_day": recent_history,
        "cau_hoi_nguoi_dung": question,
    }
    knowledge_block = f"\n\nCƠ SỞ LÝ THUYẾT THAM CHIẾU:\n{knowledge_base}" if knowledge_base else ""
    user_text = (
        f"{system_prompt}{knowledge_block}\n\n"
        f"DỮ LIỆU CA HIỆN TẠI (JSON):\n{json.dumps(user_payload, ensure_ascii=False)}"
    )

    body: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": {
            "temperature": 0.35,
            "maxOutputTokens": 1200,
        },
    }
    if model_name.startswith("gemini-"):
        body["generationConfig"]["responseMimeType"] = "application/json"
    if "3.1-flash-lite" in model_name or "2.5-flash-lite" in model_name:
        body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}

    url = GEMINI_ENDPOINT.format(model=model_name)
    max_attempts = 2 if allow_retry else 1
    for attempt in range(max_attempts):
        try:
            resp = httpx.post(url, params={"key": api_key}, json=body, timeout=15.0)
            if resp.status_code == 503 and attempt == 0 and allow_retry:
                logger.warning("Gemini API %s returned HTTP 503, retrying once...", model_name)
                time.sleep(0.8)
                continue
            if resp.status_code != 200:
                logger.warning("Gemini API %s returned HTTP %s: %s", model_name, resp.status_code, resp.text[:200])
                return None

            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return None
            parts = candidates[0].get("content", {}).get("parts") or []
            raw_text = "".join(p.get("text", "") for p in parts)
            parsed = _parse_llm_json(raw_text)

            sections = [
                ChatSection(heading=str(s["heading"]), body=str(s["body"]))
                for s in parsed["answer_sections"]
                if isinstance(s, dict) and s.get("heading") and s.get("body")
            ]
            if not sections:
                return None

            suggested = [str(q) for q in (parsed.get("suggested_questions") or [])[:3] if q]
            if not suggested:
                suggested = [
                    "Giải thích ý nghĩa tỉ lệ diện tích và tỉ lệ Cao / Rộng của vùng tổn thương?",
                    "Dấu hiệu siêu âm nào giúp phân biệt lành tính và ác tính?",
                    "Khi nào cần chỉ định sinh thiết hoặc chụp nhũ ảnh bổ sung?",
                ]

            return ChatResponse(
                mode="llm_grounded",
                answer_sections=sections,
                suggested_questions=suggested,
                disclaimer=MEDICAL_DISCLAIMER,
            )
        except Exception as exc:
            logger.warning("Gemini API %s failed: %s", model_name, exc)
            return None
    return None


def _rule_grounded_response(
    question: str,
    clinical_note: Optional[str] = None,
    analysis_context: Optional[Dict] = None,
) -> ChatResponse:
    """Deterministic fallback responder that still prioritizes the user's question."""
    q_lower = question.casefold()
    sections: List[ChatSection] = []

    is_case_specific = bool(
        analysis_context
        and "segmentation" in analysis_context
        and any(k in q_lower for k in ("ca này", "ca nay", "ảnh này", "anh nay", "kết quả", "ket qua", "cơ sở", "co so", "nhận định", "nhan dinh", "tại sao", "tai sao", "vì sao", "vi sao"))
    )

    if is_case_specific:
        pass
    elif any(k in q_lower for k in ("song song", "mặt da", "mat da", "nằm ngang", "nam ngang", "trục dọc", "truc doc", "hướng trục", "huong truc")):
        sections.append(
            ChatSection(
                heading="Ý nghĩa hướng phát triển theo chiều ngang hoặc chiều dọc",
                body=(
                    "Trên siêu âm tuyến vú, tổn thương 'phát triển theo chiều ngang' (bề rộng lớn hơn chiều cao) "
                    "thường gặp ở các khối lành tính như u xơ tuyến vú hoặc nang đơn thuần vì chúng phát triển men theo mặt phẳng mô tự nhiên. "
                    "Ngược lại, tổn thương phát triển theo 'chiều dọc' (chiều cao lớn hơn bề rộng) gợi ý khối u có xu hướng "
                    "phát triển xuyên qua các lớp mô, nên cần được bác sĩ đánh giá kỹ hơn."
                ),
            )
        )
    elif any(k in q_lower for k in ("đường bờ", "duong bo", "ranh giới", "ranh gioi", "khía lõm", "tua gai")):
        sections.append(
            ChatSection(
                heading="Ý nghĩa đặc điểm đường bờ khối u",
                body=(
                    "Đường bờ đều, ranh giới rõ nét thường liên quan đến tổn thương lành tính có vỏ bọc gọn. "
                    "Khi đường bờ không đều, đa cung nhỏ, có khía lõm hoặc tua gai xâm nhập mô xung quanh, "
                    "đây là dấu hiệu hình thái cần lưu ý nguy cơ ác tính."
                ),
            )
        )
    elif any(k in q_lower for k in ("giảm âm", "giam am", "tăng âm", "tang am", "hồi âm", "hoi am", "bóng cản", "bong can", "đồng nhất", "dong nhat")):
        sections.append(
            ChatSection(
                heading="Ý nghĩa độ hồi âm và hiệu ứng âm phía sau",
                body=(
                    "Giảm âm nghĩa là vùng tổn thương tối hơn mô mỡ/mô tuyến xung quanh trên ảnh siêu âm; "
                    "cấu trúc bên trong không đồng nhất thường gặp khi mô u tăng sinh phức tạp hoặc có hoại tử/vôi hóa nhỏ. "
                    "Ở phía sau khối u, hiện tượng tăng âm phía sau thường gặp ở nang chứa dịch lành tính, "
                    "còn bóng cản âm phía sau (vùng tối kéo dài bên dưới) là dấu hiệu hay gặp ở tổn thương xơ hóa hoặc ác tính."
                ),
            )
        )
    elif any(k in q_lower for k in ("chuẩn bị", "chuan bi", "đi khám", "di kham")):
        sections.append(
            ChatSection(
                heading="Chuẩn bị trước khi đi khám chuyên khoa Vú",
                body=(
                    "Bạn nên mang theo toàn bộ kết quả siêu âm, chụp nhũ ảnh và hồ sơ bệnh án cũ (nếu có). "
                    "Mặc trang phục rời hai mảnh để thuận tiện khi thăm khám và siêu âm; tránh thoa phấn, "
                    "kem dưỡng hoặc lăn khử mùi vùng ngực/nách vào ngày chụp nhũ ảnh. Ghi chú sẵn các triệu chứng "
                    "như thời điểm phát hiện khối u, cảm giác đau theo chu kỳ kinh hay tiền sử gia đình."
                ),
            )
        )
    elif any(k in q_lower for k in ("bi-rads", "birads", "thang", "phân độ", "phan do")):
        sections.append(
            ChatSection(
                heading="Tham chiếu thang đo BI-RADS",
                body=(
                    "BI-RADS phân nhóm hình ảnh tuyến vú từ 0 đến 6: nhóm 2 là lành tính điển hình, "
                    "nhóm 3 theo dõi định kỳ (nguy cơ ác tính <2%), nhóm 4 nghi ngờ (cần sinh thiết), "
                    "nhóm 5 nghi ngờ rất cao (>=95%). Việc gán mã BI-RADS chính thức cần bác sĩ chẩn đoán hình ảnh."
                ),
            )
        )
    elif any(k in q_lower for k in ("sinh thiết", "sinh thiet", "lõi kim", "dau khong", "đau không")):
        sections.append(
            ChatSection(
                heading="Thông tin về sinh thiết lõi kim tuyến vú",
                body=(
                    "Sinh thiết lõi kim được thực hiện dưới hướng dẫn siêu âm sau khi gây tê tại chỗ, "
                    "nên người bệnh thường chỉ thấy hơi tức nhẹ chứ không đau nhiều. Thủ thuật diễn ra nhanh "
                    "(khoảng 15–20 phút) và là tiêu chuẩn vàng để xác định chính xác bản chất lành hay ác tính."
                ),
            )
        )
    elif any(k in q_lower for k in ("lành", "ác", "lanh", "ac", "phân biệt", "phan biet")):
        sections.append(
            ChatSection(
                heading="Dấu hiệu siêu âm phân biệt lành tính và ác tính",
                body=(
                    "Trên siêu âm vú, tổn thương lành tính thường có bờ đều, hình bầu dục nằm ngang, "
                    "ranh giới rõ. Tổn thương nghi ngờ ác tính thường có bờ tua gai hoặc đa cung, "
                    "phát triển theo trục dọc, giảm âm không đồng nhất hoặc có bóng cản âm phía sau. "
                    "Chẩn đoán xác định bắt buộc dựa vào mô bệnh học."
                ),
            )
        )

    if not sections and analysis_context and "segmentation" in analysis_context:
        seg = analysis_context["segmentation"]
        cls_info = analysis_context.get("classification", {})
        lesion_count = seg.get("lesion_count", 0)
        area_pct = seg.get("area_ratio_percent", 0.0)
        bbox = seg.get("primary_bbox")

        if lesion_count == 0:
            sections.append(
                ChatSection(
                    heading="Nhận định từ ảnh siêu âm hiện tại",
                    body="Không ghi nhận vùng tổn thương vượt ngưỡng phát hiện trên khung hình này.",
                )
            )
        else:
            morph = seg.get("morphology") or {}
            morph_text = ""
            if morph:
                morph_text = (
                    f" Đặc trưng phân tích được: {morph.get('orientation_label')}, "
                    f"{morph.get('margin_label')}, {morph.get('echogenicity_label')}, "
                    f"{morph.get('texture_label')}, {morph.get('posterior_label')}."
                )
            sections.append(
                ChatSection(
                    heading="Nhận định từ ảnh siêu âm hiện tại",
                    body=(
                        f"Phát hiện {lesion_count} vùng nghi ngờ tổn thương, chiếm khoảng {area_pct}% "
                        f"diện tích khung hình.{morph_text}"
                    ),
                )
            )

        if cls_info.get("status") == "ready":
            cls_vi = CLASS_NAME_VI.get(cls_info.get("predicted_class"), cls_info.get("predicted_class"))
            sections.append(
                ChatSection(
                    heading="Đánh giá mức độ nguy cơ",
                    body=(
                        f"Nhóm nghi ngờ: {cls_vi} ({cls_info.get('confidence_percent')}%). "
                        f"Mức độ: {cls_info.get('risk_level')}."
                    ),
                )
            )

    if not sections:
        sections.append(
            ChatSection(
                heading="Giải đáp lâm sàng",
                body=(
                    "Bạn có thể tải ảnh siêu âm tuyến vú ở khung bên trái để xem vùng khoanh nghi ngờ, "
                    "hoặc đặt câu hỏi cụ thể về kết quả chụp và cách theo dõi."
                ),
            )
        )

    if clinical_note:
        sections.append(
            ChatSection(
                heading="Ghi chú lâm sàng đã nhập",
                body=f"Thông tin bổ sung: {clinical_note}",
            )
        )

    suggested = [
        "Giải thích ý nghĩa tỉ lệ diện tích và tỉ lệ Cao / Rộng của vùng tổn thương?",
        "Dấu hiệu siêu âm nào giúp phân biệt lành tính và ác tính?",
        "Khi nào cần chỉ định sinh thiết hoặc chụp nhũ ảnh bổ sung?",
    ]

    return ChatResponse(
        mode="rule_grounded",
        answer_sections=sections,
        suggested_questions=suggested,
        disclaimer=MEDICAL_DISCLAIMER,
    )


def answer_clinical_question(
    question: str,
    clinical_note: Optional[str] = None,
    analysis_context: Optional[Dict] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> ChatResponse:
    """Route question through Gemini Flash Lite -> Gemini Flash -> rule-based fallback."""
    compact_context = _extract_compact_context(analysis_context)
    hist = history or []

    candidate_models = []
    for m in (
        GEMINI_PRIMARY_MODEL,
        GEMINI_FALLBACK_MODEL,
        "gemini-3-flash-preview",
        "gemini-3.6-flash",
    ):
        if m and m not in candidate_models:
            candidate_models.append(m)

    for idx, model_name in enumerate(candidate_models):
        if model_name:
            llm_reply = _call_gemini_rest(
                model_name=model_name,
                question=question,
                clinical_note=clinical_note,
                compact_context=compact_context,
                history=hist,
                allow_retry=(idx == 0),
            )
            if llm_reply is not None:
                return llm_reply

    return _rule_grounded_response(
        question=question,
        clinical_note=clinical_note,
        analysis_context=analysis_context,
    )
