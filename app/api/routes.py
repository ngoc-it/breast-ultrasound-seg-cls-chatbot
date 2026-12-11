"""FastAPI route definitions for health, image analysis, and clinical chat."""

from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile

from app.schemas.analysis import (
    AnalyzeResponse,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    PdfReportRequest,
)
from app.services.chat_service import answer_clinical_question
from app.services.classification_service import ClassificationService
from app.services.pdf_service import generate_clinical_pdf
from app.services.preprocessing import decode_image_bytes
from app.services.segmentation_service import SegmentationService

router = APIRouter(prefix="/api", tags=["busi-clinical"])

segmentation_service = SegmentationService()
classification_service = ClassificationService()


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service status and model readiness."""
    return HealthResponse(
        status="ok",
        segmentation=segmentation_service.status(),
        classification=classification_service.status(),
    )


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_image(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(default=None),
    gt_mask: Optional[UploadFile] = File(default=None),
) -> AnalyzeResponse:
    """Run segmentation (and classification if loaded) on an uploaded ultrasound image."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = decode_image_bytes(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    gt_image = None
    if gt_mask is not None and gt_mask.filename:
        gt_bytes = await gt_mask.read()
        if gt_bytes:
            try:
                gt_image = decode_image_bytes(gt_bytes)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid ground truth mask: {exc}") from exc

    if threshold is not None and not (0.05 <= threshold <= 0.95):
        raise HTTPException(status_code=400, detail="Threshold must be between 0.05 and 0.95.")

    try:
        seg_result = segmentation_service.predict(image, threshold=threshold, gt_mask_image=gt_image)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    cls_result = classification_service.predict(image)

    if seg_result.lesion_count == 0:
        summary = f"Không phát hiện vùng tổn thương vượt ngưỡng {seg_result.threshold_used}."
    else:
        summary = (
            f"Phát hiện {seg_result.lesion_count} vùng nghi ngờ ({seg_result.area_ratio_percent}% diện tích)."
        )
    if seg_result.has_ground_truth:
        summary += f" IoU={seg_result.iou}, Recall={seg_result.recall}."
    if cls_result.status == "ready" and cls_result.predicted_class:
        summary += f" Phân loại: {cls_result.predicted_class} ({cls_result.confidence_percent}%)."
    else:
        summary += " Phân loại: chờ tệp .pt."

    height, width = image.shape[:2]
    return AnalyzeResponse(
        image_width=int(width),
        image_height=int(height),
        segmentation=seg_result,
        classification=cls_result,
        summary_text=summary,
    )


@router.post("/chat", response_model=ChatResponse)
def clinical_chat(payload: ChatRequest) -> ChatResponse:
    """Answer clinical questions grounded in the active ultrasound analysis."""
    return answer_clinical_question(
        question=payload.question,
        clinical_note=payload.clinical_note,
        analysis_context=payload.analysis_context,
        history=payload.history,
    )


@router.post("/export-pdf")
def export_pdf_report(payload: PdfReportRequest) -> Response:
    """Generate and return a hospital-style breast ultrasound PDF report."""
    if not payload.analysis_context or "segmentation" not in payload.analysis_context:
        raise HTTPException(status_code=400, detail="Chưa có dữ liệu phân tích ảnh để xuất PDF.")

    pdf_bytes = generate_clinical_pdf(
        analysis_context=payload.analysis_context,
        clinical_note=payload.clinical_note,
        chat_sections=payload.chat_sections,
        preferred_layer=payload.preferred_layer,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="phieu-ket-qua-sieu-am-vu.pdf"'},
    )
