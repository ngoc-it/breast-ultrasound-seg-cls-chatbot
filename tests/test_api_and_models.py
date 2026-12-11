"""Integration tests for model loading, image analysis, and clinical chat endpoints."""

import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _make_sample_ultrasound_png() -> bytes:
    """Create a synthetic grayscale ultrasound-like PNG for endpoint verification."""
    rng = np.random.default_rng(42)
    arr = rng.integers(30, 110, size=(256, 256), dtype=np.uint8)
    arr[90:150, 100:160] = 20
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint_loads_both_models():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["segmentation"]["loaded"] is True
    assert data["segmentation"]["architecture"] == "ResNet34-Attention-UNet"
    assert data["classification"]["loaded"] is True
    assert data["classification"]["architecture"] == "EfficientNetV2-S"


def test_analyze_endpoint_returns_segmentation_and_classification():
    png_bytes = _make_sample_ultrasound_png()
    resp = client.post(
        "/api/analyze",
        files={"file": ("sample.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["segmentation"]["threshold_used"] == 0.5
    assert data["image_width"] == 256
    assert data["image_height"] == 256
    assert data["segmentation"]["has_ground_truth"] is False
    assert data["segmentation"]["iou"] is None
    assert data["segmentation"]["overlay_image_b64"].startswith("data:image/png;base64,")
    if data["segmentation"]["lesion_count"] > 0:
        assert data["segmentation"]["morphology"] is not None
        assert "margin_label" in data["segmentation"]["morphology"]
    assert data["classification"]["status"] == "ready"
    assert data["classification"]["predicted_class"] in ("benign", "malignant", "normal")
    assert set(data["classification"]["probabilities"].keys()) == {"benign", "malignant", "normal"}


def test_analyze_with_ground_truth_mask_computes_iou_and_recall():
    png_bytes = _make_sample_ultrasound_png()
    mask_arr = np.zeros((256, 256), dtype=np.uint8)
    mask_arr[90:150, 100:160] = 255
    buf = io.BytesIO()
    Image.fromarray(mask_arr, mode="L").save(buf, format="PNG")
    gt_bytes = buf.getvalue()

    resp = client.post(
        "/api/analyze",
        files={
            "file": ("sample.png", png_bytes, "image/png"),
            "gt_mask": ("sample_mask.png", gt_bytes, "image/png"),
        },
        data={"threshold": "0.34"},
    )
    assert resp.status_code == 200
    seg = resp.json()["segmentation"]
    assert seg["has_ground_truth"] is True
    assert isinstance(seg["iou"], float)
    assert isinstance(seg["recall"], float)


def test_chat_endpoint_returns_structured_sections():
    resp = client.post(
        "/api/chat",
        json={
            "question": "Giải thích dấu hiệu lành tính và ác tính trên siêu âm vú?",
            "clinical_note": "Nữ 40 tuổi",
            "analysis_context": None,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] in ("llm_grounded", "rule_grounded")
    assert len(data["answer_sections"]) >= 1
    assert data["disclaimer"]


def test_favicon_and_local_lucide_served():
    assert client.get("/favicon.ico").status_code == 200
    assert client.get("/static/vendor/lucide.min.js").status_code == 200


def test_export_pdf_endpoint_returns_valid_pdf():
    png_bytes = _make_sample_ultrasound_png()
    analyze_resp = client.post(
        "/api/analyze",
        files={"file": ("sample.png", png_bytes, "image/png")},
        data={"threshold": "0.34"},
    )
    assert analyze_resp.status_code == 200
    analysis_data = analyze_resp.json()

    pdf_resp = client.post(
        "/api/export-pdf",
        json={
            "analysis_context": analysis_data,
            "clinical_note": "Nữ 42 tuổi, kiểm tra định kỳ",
            "chat_sections": [
                {"heading": "Nhận định tổng quan", "body": "Khối tổn thương khu trú, cần theo dõi định kỳ."}
            ],
            "preferred_layer": "contour",
        },
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")
