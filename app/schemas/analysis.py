"""Pydantic schemas for breast ultrasound analysis and clinical chat."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class ModelStatus(BaseModel):
    """Availability and metadata for loaded inference models."""

    loaded: bool
    architecture: str
    checkpoint_name: str
    device: str
    message: str


class HealthResponse(BaseModel):
    """System health and model readiness response."""

    status: str
    segmentation: ModelStatus
    classification: ModelStatus


class LesionBoundingBox(BaseModel):
    """Pixel bounding box and aspect ratio of the primary lesion."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int
    width: int
    height: int
    aspect_ratio_hw: float


class SegmentationResult(BaseModel):
    """Segmentation outputs, morphometrics, optional GT metrics, and encoded preview layers."""

    threshold_used: float
    lesion_count: int
    area_pixels: int
    area_ratio_percent: float
    has_ground_truth: bool = False
    iou: Optional[float] = None
    recall: Optional[float] = None
    primary_bbox: Optional[LesionBoundingBox] = None
    original_image_b64: str
    preprocessed_image_b64: str
    overlay_image_b64: str
    contour_image_b64: str
    mask_image_b64: str


class ClassificationResult(BaseModel):
    """Three-class classification result or pending status."""

    status: str = Field(description="'ready' when model is loaded, 'pending_model' otherwise")
    predicted_class: Optional[str] = None
    confidence_percent: Optional[float] = None
    probabilities: Dict[str, float] = Field(default_factory=dict)
    risk_level: Optional[str] = None
    message: str


class AnalyzeResponse(BaseModel):
    """Combined response returned by POST /api/analyze."""

    image_width: int
    image_height: int
    segmentation: SegmentationResult
    classification: ClassificationResult
    summary_text: str


class ChatRequest(BaseModel):
    """Contextual Q&A request grounded in current analysis metrics."""

    question: str = Field(min_length=1, max_length=2000)
    clinical_note: Optional[str] = Field(default=None, max_length=1000)
    analysis_context: Optional[Dict] = None
    history: List[Dict[str, str]] = Field(default_factory=list)


class ChatSection(BaseModel):
    """Structured clinical response section."""

    heading: str
    body: str


class ChatResponse(BaseModel):
    """Structured Q&A response with follow-up prompts and disclaimer."""

    mode: str = Field(description="'rule_grounded' now; 'llm_grounded' when LLM is connected")
    answer_sections: List[ChatSection]
    suggested_questions: List[str]
    disclaimer: str
