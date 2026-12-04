"""Clinical Q&A service grounded in breast ultrasound segmentation and classification.

Uses Gemini 3.5 Flash Lite as primary LLM, Gemma 4 31B as automatic fallback,
and deterministic rule-based responses if offline or without an API key.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import httpx

from app.config import BASE_DIR, GEMINI_API_KEY, GEMINI_FALLBACK_MODEL, GEMINI_PRIMARY_MODEL
from app.schemas.analysis import ChatResponse, ChatSection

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

SYSTEM_PROMPT = """Bạn là Bác sĩ Trợ lý Tư vấn Chẩn đoán Hình ảnh Tuyến vú. Hãy trả lời chuẩn mực, dễ hiểu, đồng cảm và ĐÚNG TRỌNG TÂM CÂU HỎI của người dùng.

QUY TẮC SỐ 1 — TRẢ LỜI ĐÚNG CÂU HỎI (QUAN TRỌNG NHẤT):
- Luôn ưu tiên trả lời TRỰC TIẾP vào `cau_hoi_nguoi_dung`.
- Nếu người dùng hỏi về **kết quả ảnh siêu âm vừa tải** (ví dụ: "Giải thích kết quả ca này", "Tổn thương này có sao không?"): hãy phân tích rõ số vùng, kích thước tương đối, hình dáng (ngang/dọc), mức độ nghi ngờ từ `ket_qua_phan_tich_anh`, giải thích nếu hình dáng ngang nhưng nghi ngờ ác tính cao (do cấu trúc bên trong và đường bờ), và nêu bước tiếp theo.
- Nếu người dùng hỏi **câu hỏi cụ thể khác** (ví dụ: "Cần chuẩn bị gì trước khi đi khám?", "Sinh thiết có đau không?", "Thang đo BI-RADS là gì?", "Chế độ ăn uống/theo dõi thế nào?"): hãy **tập trung 100% trả lời đúng câu hỏi đó** thật chi tiết, thực tế; chỉ liên hệ ngắn gọn 1 câu với ca hiện tại nếu thật sự hữu ích, **TUYỆT ĐỐI KHÔNG lặp lại máy móc toàn bộ thông số ảnh**.

RÀNG BUỘC NGÔN NGỮ & VĂN PHONG:
1. **Thuần Việt chuẩn y khoa:** CẤM dùng từ tiếng Anh kỹ thuật (`wider-than-tall`, `taller-than-wide`, `benign`, `malignant`, `normal`, `mammography`, `aspect_ratio_hw`, `bounding box`, `mask`, `pixel`, `threshold`). Chỉ dùng `BI-RADS` khi người dùng hỏi về thang đo này.
2. **Không nói kiểu đọc log máy:** Không nhắc tên biến JSON, không liệt kê lại bảng 3 con số xác suất hay số pixel.
3. **Điềm tĩnh, khách quan:** Với ca nghi ngờ ác tính, nhấn mạnh đây là sàng lọc hình ảnh ban đầu và cần thăm khám, sinh thiết lõi kim để chẩn đoán xác định. Không tự gán mã BI-RADS nếu bác sĩ chưa kết luận.
4. Nếu câu hỏi hoàn toàn ngoài lĩnh vực y tế tuyến vú, lịch sự từ chối và mời người dùng hỏi về chủ đề chuyên môn này.
5. Chỉ dùng số liệu thật có trong `ket_qua_phan_tich_anh`, không tự bịa số liệu.

ĐỊNH DẠNG ĐẦU RA (JSON hợp lệ, không markdown thừa, 1 đến 3 mục tùy độ dài câu hỏi):
{
  "answer_sections": [
    {"heading": "Tiêu đề sát với câu hỏi", "body": "Nội dung trả lời trực diện, súc tích, dễ hiểu"}
  ],
  "suggested_questions": [
    "Câu hỏi gợi ý tiếp theo 1?",
    "Câu hỏi gợi ý tiếp theo 2?",
    "Câu hỏi gợi ý tiếp theo 3?"
  ]
}"""


def _extract_compact_context(analysis_context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Strip heavy base64 images and keep only quantitative clinical metrics."""
    if not analysis_context:
        return {"trang_thai": "Chưa có ảnh siêu âm nào được tải lên."}

    seg = analysis_context.get("segmentation", {})
    cls_info = analysis_context.get("classification", {})
    pred_cls = cls_info.get("predicted_class")
    return {
        "phan_doan": {
            "so_vung_nghi_ngo": seg.get("lesion_count", 0),
            "ti_le_dien_tich_phan_tram": seg.get("area_ratio_percent", 0.0),
            "hop_bao_vung_chinh": seg.get("primary_bbox"),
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
) -> Optional[ChatResponse]:
    """Call Google Generative Language REST API for a single model."""
    api_key = GEMINI_API_KEY or os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        load_dotenv(BASE_DIR / ".env", override=True)
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    recent_history = history[-6:] if history else []
    user_payload = {
        "ket_qua_phan_tich_anh": compact_context,
        "ghi_chu_lam_sang": clinical_note or "Không có",
        "lich_su_hoi_thoai_gan_day": recent_history,
        "cau_hoi_nguoi_dung": question,
    }
    user_text = (
        f"{SYSTEM_PROMPT}\n\n"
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

    url = GEMINI_ENDPOINT.format(model=model_name)
    try:
        resp = httpx.post(url, params={"key": api_key}, json=body, timeout=45.0)
        if resp.status_code != 200:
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
    except Exception:
        return None


def _rule_grounded_response(
    question: str,
    clinical_note: Optional[str] = None,
    analysis_context: Optional[Dict] = None,
) -> ChatResponse:
    """Deterministic fallback responder that still prioritizes the user's question."""
    q_lower = question.casefold()
    sections: List[ChatSection] = []

    if any(k in q_lower for k in ("chuẩn bị", "chuan bi", "đi khám", "di kham")):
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
            shape_note = ""
            if bbox:
                ratio = bbox.get("aspect_ratio_hw", 1.0)
                orientation = "trục dọc" if ratio > 1.0 else "nằm ngang"
                shape_note = f" Hình dáng vùng chính có xu hướng {orientation}."
            sections.append(
                ChatSection(
                    heading="Nhận định từ ảnh siêu âm hiện tại",
                    body=(
                        f"Phát hiện {lesion_count} vùng nghi ngờ tổn thương, chiếm khoảng {area_pct}% "
                        f"diện tích khung hình.{shape_note}"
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
    """Route question through Gemini 3.5 Flash Lite -> Gemma 4 31B -> rule-based fallback."""
    compact_context = _extract_compact_context(analysis_context)
    hist = history or []

    for model_name in (GEMINI_PRIMARY_MODEL, GEMINI_FALLBACK_MODEL):
        if model_name:
            llm_reply = _call_gemini_rest(
                model_name=model_name,
                question=question,
                clinical_note=clinical_note,
                compact_context=compact_context,
                history=hist,
            )
            if llm_reply is not None:
                return llm_reply

    return _rule_grounded_response(
        question=question,
        clinical_note=clinical_note,
        analysis_context=analysis_context,
    )
