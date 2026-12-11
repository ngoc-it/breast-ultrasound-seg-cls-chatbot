"""Hospital-style breast ultrasound PDF report generator using fpdf2."""

import base64
from datetime import datetime
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fpdf import FPDF
from PIL import Image

from app.schemas.analysis import ChatSection
from app.services.chat_service import CLASS_NAME_VI, MEDICAL_DISCLAIMER

FONT_DIR = Path("C:/Windows/Fonts")
FONT_REGULAR = FONT_DIR / "arial.ttf"
FONT_BOLD = FONT_DIR / "arialbd.ttf"
FONT_ITALIC = FONT_DIR / "ariali.ttf"


def _decode_data_uri(data_uri: str) -> bytes:
    """Extract raw PNG bytes from a base64 data URI."""
    if "," in data_uri:
        _, b64_part = data_uri.split(",", 1)
    else:
        b64_part = data_uri
    return base64.b64decode(b64_part)


def _fit_image_box(img_bytes: bytes, box_w: float, box_h: float) -> Tuple[float, float]:
    """Compute aspect-preserving (width, height) in mm within a bounding box."""
    with Image.open(io.BytesIO(img_bytes)) as img:
        w_px, h_px = img.size
    if w_px <= 0 or h_px <= 0:
        return box_w, box_h
    scale = min(box_w / w_px, box_h / h_px)
    return w_px * scale, h_px * scale


def _register_fonts(pdf: FPDF) -> str:
    """Register Vietnamese-capable Unicode fonts and return the family name."""
    if FONT_REGULAR.is_file() and FONT_BOLD.is_file():
        pdf.add_font("HospitalSans", "", str(FONT_REGULAR))
        pdf.add_font("HospitalSans", "B", str(FONT_BOLD))
        if FONT_ITALIC.is_file():
            pdf.add_font("HospitalSans", "I", str(FONT_ITALIC))
        else:
            pdf.add_font("HospitalSans", "I", str(FONT_REGULAR))
        return "HospitalSans"
    return "Helvetica"


def _draw_section_header(pdf: FPDF, font_family: str, title: str) -> None:
    """Render a clean clinical section heading bar."""
    pdf.set_fill_color(236, 244, 248)
    pdf.set_text_color(12, 74, 110)
    pdf.set_font(font_family, "B", 10)
    pdf.cell(0, 7, f"  {title}", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_text_color(20, 30, 40)


def _build_default_summary(seg: Dict[str, Any], cls_info: Dict[str, Any]) -> List[ChatSection]:
    """Build concise clinical summary sections when user has not chatted yet."""
    lesion_count = seg.get("lesion_count", 0)
    area_pct = seg.get("area_ratio_percent", 0.0)
    bbox = seg.get("primary_bbox")

    if lesion_count == 0:
        seg_text = "Không ghi nhận vùng tổn thương vượt ngưỡng phát hiện trên lát cắt siêu âm này."
    else:
        shape_text = ""
        if bbox:
            ratio = bbox.get("aspect_ratio_hw", 1.0)
            if ratio > 1.0:
                orient = "chiều cao lớn hơn bề rộng"
            elif ratio < 1.0:
                orient = "bề rộng lớn hơn chiều cao"
            else:
                orient = "chiều cao bằng bề rộng"
            shape_text = f" Vùng tổn thương chính có xu hướng {orient} (tỉ lệ Cao/Rộng: {ratio})."
        seg_text = (
            f"Ghi nhận {lesion_count} vùng nghi ngờ tổn thương, chiếm khoảng {area_pct}% diện tích khung hình.{shape_text}"
        )

    sections = [ChatSection(heading="Nhận định hình ảnh", body=seg_text)]

    if cls_info.get("status") == "ready":
        pred_vi = CLASS_NAME_VI.get(cls_info.get("predicted_class"), cls_info.get("predicted_class"))
        conf = cls_info.get("confidence_percent")
        risk = cls_info.get("risk_level") or ""
        sections.append(
            ChatSection(
                heading="Đánh giá nguy cơ & Khuyến nghị",
                body=(
                    f"Phân loại gợi ý: {pred_vi} ({conf}%). Mức độ đánh giá: {risk}. "
                    "Đề nghị bác sĩ chuyên khoa thăm khám lâm sàng và đối chiếu thêm cận lâm sàng cần thiết."
                ),
            )
        )
    return sections


def generate_clinical_pdf(
    analysis_context: Dict[str, Any],
    clinical_note: Optional[str] = None,
    chat_sections: Optional[List[ChatSection]] = None,
    preferred_layer: str = "contour",
) -> bytes:
    """Generate a single-page A4 hospital-style breast ultrasound PDF report."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(14, 12, 14)
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()

    font = _register_fonts(pdf)
    now = datetime.now()
    report_code = f"US-{now.strftime('%Y%m%d-%H%M%S')}"
    timestamp_str = now.strftime("%d/%m/%Y %H:%M")

    # 1. Top Hospital Banner
    pdf.set_font(font, "B", 10)
    pdf.set_text_color(12, 74, 110)
    pdf.cell(112, 5, "TRẠM CHẨN ĐOÁN HÌNH ẢNH TUYẾN VÚ", new_x="RIGHT", new_y="TOP")
    pdf.set_font(font, "", 9)
    pdf.set_text_color(70, 85, 100)
    pdf.cell(70, 5, f"Mã phiếu: {report_code}", align="R", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(font, "", 9)
    pdf.cell(112, 5, "Hệ thống hỗ trợ phân đoạn & phân loại siêu âm vú", new_x="RIGHT", new_y="TOP")
    pdf.cell(70, 5, f"Ngày giờ: {timestamp_str}", align="R", new_x="LMARGIN", new_y="NEXT")

    pdf.set_draw_color(12, 74, 110)
    pdf.set_line_width(0.5)
    pdf.line(14, pdf.get_y() + 2, 196, pdf.get_y() + 2)
    pdf.ln(5)

    # Report Title
    pdf.set_font(font, "B", 14)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, "PHIẾU KẾT QUẢ PHÂN TÍCH SIÊU ÂM TUYẾN VÚ", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # 2. Clinical Info
    _draw_section_header(pdf, font, "I. THÔNG TIN LÂM SÀNG & KỸ THUẬT")
    img_w = analysis_context.get("image_width", "--")
    img_h = analysis_context.get("image_height", "--")
    note_display = clinical_note.strip() if clinical_note and clinical_note.strip() else "Không ghi nhận"

    pdf.set_font(font, "B", 9)
    pdf.cell(38, 6, "Ghi chú lâm sàng:", new_x="RIGHT", new_y="TOP")
    pdf.set_font(font, "", 9)
    pdf.multi_cell(144, 6, note_display, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(font, "B", 9)
    pdf.cell(38, 6, "Kích thước ảnh:", new_x="RIGHT", new_y="TOP")
    pdf.set_font(font, "", 9)
    pdf.cell(0, 6, f"{img_w} x {img_h} px", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # 3. Side-by-side Ultrasound Images
    seg = analysis_context.get("segmentation", {})
    _draw_section_header(pdf, font, "II. HÌNH ẢNH SIÊU ÂM ĐỐI CHIẾU")

    orig_b64 = seg.get("original_image_b64", "")
    annotated_key = "overlay_image_b64" if preferred_layer == "overlay" else "contour_image_b64"
    annotated_b64 = seg.get(annotated_key) or seg.get("contour_image_b64") or orig_b64
    annotated_label = "Ảnh khoanh vùng (Lớp phủ)" if preferred_layer == "overlay" else "Ảnh khoanh vùng (Đường viền)"

    box_w, box_h = 88.0, 56.0
    start_y = pdf.get_y()
    left_x, right_x = 14.0, 108.0

    pdf.set_draw_color(200, 212, 224)
    pdf.set_line_width(0.3)
    pdf.rect(left_x, start_y, box_w, box_h)
    pdf.rect(right_x, start_y, box_w, box_h)

    if orig_b64:
        orig_bytes = _decode_data_uri(orig_b64)
        w1, h1 = _fit_image_box(orig_bytes, box_w - 4, box_h - 4)
        pdf.image(io.BytesIO(orig_bytes), x=left_x + (box_w - w1) / 2, y=start_y + (box_h - h1) / 2, w=w1, h=h1)

    if annotated_b64:
        ann_bytes = _decode_data_uri(annotated_b64)
        w2, h2 = _fit_image_box(ann_bytes, box_w - 4, box_h - 4)
        pdf.image(io.BytesIO(ann_bytes), x=right_x + (box_w - w2) / 2, y=start_y + (box_h - h2) / 2, w=w2, h=h2)

    pdf.set_y(start_y + box_h + 1)
    pdf.set_font(font, "I", 8.5)
    pdf.set_text_color(70, 85, 100)
    pdf.cell(box_w, 5, "Hình 1: Ảnh siêu âm gốc", align="C", new_x="RIGHT", new_y="TOP")
    pdf.set_x(right_x)
    pdf.cell(box_w, 5, f"Hình 2: {annotated_label}", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(20, 30, 40)
    pdf.ln(3)

    # 4. Quantitative & Classification Table
    _draw_section_header(pdf, font, "III. KẾT QUẢ PHÂN TÍCH ĐỊNH LƯỢNG & PHÂN LOẠI")
    bbox = seg.get("primary_bbox")
    aspect_str = f"{bbox.get('aspect_ratio_hw')}" if bbox else "--"
    area_str = f"{seg.get('area_ratio_percent', 0.0)}%"

    cls_info = analysis_context.get("classification", {})
    if cls_info.get("status") == "ready":
        pred_vi = CLASS_NAME_VI.get(cls_info.get("predicted_class"), cls_info.get("predicted_class"))
        cls_str = f"{pred_vi} ({cls_info.get('confidence_percent')}%)"
        risk_str = cls_info.get("risk_level") or "--"
        probs = cls_info.get("probabilities") or {}
        prob_str = ", ".join(f"{CLASS_NAME_VI.get(k, k)}: {v}%" for k, v in probs.items())
    else:
        cls_str = "Chưa kích hoạt"
        risk_str = "--"
        prob_str = "--"

    rows = [
        ("Số vùng nghi ngờ tổn thương", str(seg.get("lesion_count", 0))),
        ("Diện tích vùng tổn thương", area_str),
        ("Tỉ lệ Cao / Rộng (vùng chính)", aspect_str),
        ("Phân loại gợi ý", cls_str),
        ("Mức độ nguy cơ", risk_str),
        ("Phân bố xác suất 3 nhóm", prob_str),
    ]

    pdf.set_draw_color(210, 220, 230)
    for label, value in rows:
        pdf.set_font(font, "B", 9)
        pdf.set_fill_color(248, 250, 252)
        pdf.cell(62, 6.5, f" {label}", border=1, fill=True, new_x="RIGHT", new_y="TOP")
        pdf.set_font(font, "", 9)
        pdf.cell(120, 6.5, f" {value}", border=1, new_x="LMARGIN", new_y="NEXT")

    morph = seg.get("morphology")
    if morph:
        morph_summary = (
            f"{morph.get('orientation_label')}; {morph.get('margin_label')}; "
            f"{morph.get('echogenicity_label')}; {morph.get('texture_label')}; "
            f"{morph.get('posterior_label')}."
        )
        pdf.set_font(font, "B", 9)
        pdf.set_fill_color(248, 250, 252)
        pdf.cell(62, 10, " Đặc trưng hình thái & âm học", border=1, fill=True, new_x="RIGHT", new_y="TOP")
        pdf.set_font(font, "", 8.5)
        pdf.multi_cell(120, 5, f" {morph_summary}", border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # 5. Clinical Interpretation
    _draw_section_header(pdf, font, "IV. NHẬN ĐỊNH & KHUYẾN NGHỊ LÂM SÀNG")
    sections_to_render = chat_sections if chat_sections else _build_default_summary(seg, cls_info)
    for sec in sections_to_render[:4]:
        pdf.set_font(font, "B", 9.5)
        pdf.cell(0, 5.5, sec.heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font(font, "", 9)
        pdf.multi_cell(0, 5, sec.body, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.5)

    # 6. Signature & Disclaimer Footer
    pdf.ln(2)
    footer_y = max(pdf.get_y(), 248.0)
    if footer_y > 265.0:
        pdf.add_page()
        footer_y = pdf.get_y()
    pdf.set_y(footer_y)

    pdf.set_font(font, "I", 8)
    pdf.set_text_color(90, 100, 115)
    start_footer_y = pdf.get_y()
    pdf.multi_cell(112, 4.2, MEDICAL_DISCLAIMER, new_x="RIGHT", new_y="TOP")

    pdf.set_xy(130, start_footer_y)
    pdf.set_font(font, "", 9)
    pdf.set_text_color(20, 30, 40)
    pdf.cell(66, 5, f"Ngày {now.day:02d} tháng {now.month:02d} năm {now.year}", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(130)
    pdf.set_font(font, "B", 9)
    pdf.cell(66, 5, "Bác sĩ đọc kết quả", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(130)
    pdf.set_font(font, "I", 8)
    pdf.set_text_color(100, 110, 125)
    pdf.cell(66, 5, "(Ký và ghi rõ họ tên)", align="C", new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())
