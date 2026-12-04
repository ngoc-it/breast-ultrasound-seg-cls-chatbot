"""Breast ultrasound classification service with graceful pending-model handling."""

from pathlib import Path
from typing import Dict, Optional
import numpy as np
import torch

from app.config import (
    CLASSIFICATION_CLASSES,
    CLASSIFICATION_MODEL_PATH,
    DEVICE,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from app.models_arch.efficientnetv2_cls import build_efficientnet_v2_s
from app.schemas.analysis import ClassificationResult, ModelStatus
from app.services.preprocessing import preprocess_classification_image

RISK_LEVEL_MAP = {
    "normal": "Thấp (Không ghi nhận dấu hiệu tổn thương)",
    "benign": "Thấp - Trung bình (Hình thái lành tính - theo dõi định kỳ)",
    "malignant": "Cao (Nghi ngờ ác tính - khuyến nghị sinh thiết lâm sàng)",
}


class ClassificationService:
    """Manages optional EfficientNetV2-S checkpoint loading and inference."""

    def __init__(self, checkpoint_path: Path = CLASSIFICATION_MODEL_PATH) -> None:
        self.checkpoint_path = checkpoint_path
        self.model: Optional[torch.nn.Module] = None
        self.classes = list(CLASSIFICATION_CLASSES)
        self.input_size = IMAGE_SIZE
        self.mean = IMAGENET_MEAN
        self.std = IMAGENET_STD
        self.load_error: Optional[str] = None
        self.try_load()

    def try_load(self) -> bool:
        """Load the classification checkpoint if it exists on disk."""
        if not self.checkpoint_path.is_file():
            self.model = None
            self.load_error = "Checkpoint file not found yet."
            return False

        try:
            ckpt = torch.load(self.checkpoint_path, map_location=DEVICE, weights_only=True)
            classes = tuple(ckpt.get("classes", CLASSIFICATION_CLASSES))
            model = build_efficientnet_v2_s(num_classes=len(classes), pretrained=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.to(DEVICE).eval()

            self.model = model
            self.classes = list(classes)
            raw_size = ckpt.get("input_size", list(IMAGE_SIZE))
            self.input_size = (int(raw_size[0]), int(raw_size[1]))
            self.mean = tuple(ckpt.get("imagenet_mean", IMAGENET_MEAN))
            self.std = tuple(ckpt.get("imagenet_std", IMAGENET_STD))
            self.load_error = None
            return True
        except Exception as exc:
            self.model = None
            self.load_error = f"Failed to load checkpoint: {exc}"
            return False

    def status(self) -> ModelStatus:
        """Return model readiness metadata for /api/health."""
        if self.model is not None:
            return ModelStatus(
                loaded=True,
                architecture="EfficientNetV2-S",
                checkpoint_name=self.checkpoint_path.name,
                device=str(DEVICE),
                message="Classification model loaded and ready.",
            )
        return ModelStatus(
            loaded=False,
            architecture="EfficientNetV2-S",
            checkpoint_name=self.checkpoint_path.name,
            device=str(DEVICE),
            message=f"Pending: place {self.checkpoint_path.name} in models/ to enable classification.",
        )

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> ClassificationResult:
        """Run 3-class inference if loaded, otherwise return pending_model response."""
        if self.model is None:
            self.try_load()

        if self.model is None:
            return ClassificationResult(
                status="pending_model",
                predicted_class=None,
                confidence_percent=None,
                probabilities={},
                risk_level=None,
                message=(
                    f"Chưa có tệp trọng số phân loại ({self.checkpoint_path.name}). "
                    "Hệ thống đang chạy phân đoạn độc lập và sẽ tự động kích hoạt phân loại khi bạn bổ sung tệp .pt."
                ),
            )

        tensor = preprocess_classification_image(
            image, shape=self.input_size, mean=self.mean, std=self.std
        ).to(DEVICE)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().tolist()

        prob_map: Dict[str, float] = {
            cls_name: round(float(prob) * 100.0, 2)
            for cls_name, prob in zip(self.classes, probs)
        }
        best_idx = int(np.argmax(probs))
        best_cls = self.classes[best_idx]
        best_conf = round(float(probs[best_idx]) * 100.0, 2)

        return ClassificationResult(
            status="ready",
            predicted_class=best_cls,
            confidence_percent=best_conf,
            probabilities=prob_map,
            risk_level=RISK_LEVEL_MAP.get(best_cls, "Clinical review advised"),
            message="Classification inference completed.",
        )
