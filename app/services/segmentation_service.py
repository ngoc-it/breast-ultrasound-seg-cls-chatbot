"""Segmentation inference service backed by ResNet34AttentionUNet."""

from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import torch

from app.config import DEFAULT_SEG_THRESHOLD, DEVICE, IMAGE_SIZE, SEGMENTATION_MODEL_PATH
from app.models_arch.resnet34_att_unet import ResNet34AttentionUNet
from app.schemas.analysis import ModelStatus, SegmentationResult
from app.services.postprocessing import (
    compute_lesion_metrics,
    compute_segmentation_eval_metrics,
    extract_morphology_features,
    postprocess_mask,
    render_visual_layers,
)
from app.services.preprocessing import preprocess_segmentation_image


class SegmentationService:
    """Loads the segmentation checkpoint and runs ultrasound lesion segmentation."""

    def __init__(self, checkpoint_path: Path = SEGMENTATION_MODEL_PATH) -> None:
        self.checkpoint_path = checkpoint_path
        self.model: Optional[torch.nn.Module] = None
        self.image_size = IMAGE_SIZE
        self.default_threshold = DEFAULT_SEG_THRESHOLD
        self.best_val_iou: Optional[float] = None
        self.load_error: Optional[str] = None
        self.load()

    def load(self) -> bool:
        """Load ResNet34AttentionUNet weights from checkpoint."""
        if not self.checkpoint_path.is_file():
            self.model = None
            self.load_error = f"Checkpoint not found at {self.checkpoint_path}"
            return False

        try:
            ckpt = torch.load(self.checkpoint_path, map_location=DEVICE, weights_only=False)
            model = ResNet34AttentionUNet(pretrained=False)
            state_dict = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state_dict, strict=True)
            model.to(DEVICE).eval()

            self.model = model
            raw_size = ckpt.get("image_size", IMAGE_SIZE)
            self.image_size = (int(raw_size[0]), int(raw_size[1]))
            self.default_threshold = DEFAULT_SEG_THRESHOLD
            self.best_val_iou = ckpt.get("best_validation_iou")
            self.load_error = None
            return True
        except Exception as exc:
            self.model = None
            self.load_error = str(exc)
            return False

    def status(self) -> ModelStatus:
        """Return model readiness metadata for /api/health."""
        if self.model is not None:
            iou_note = f" (val IoU={self.best_val_iou:.3f})" if self.best_val_iou else ""
            return ModelStatus(
                loaded=True,
                architecture="ResNet34-Attention-UNet",
                checkpoint_name=self.checkpoint_path.name,
                device=str(DEVICE),
                message=f"Segmentation model loaded{iou_note}.",
            )
        return ModelStatus(
            loaded=False,
            architecture="ResNet34-Attention-UNet",
            checkpoint_name=self.checkpoint_path.name,
            device=str(DEVICE),
            message=self.load_error or "Segmentation model is not loaded.",
        )

    @torch.inference_mode()
    def predict(
        self,
        image: np.ndarray,
        threshold: Optional[float] = None,
        gt_mask_image: Optional[np.ndarray] = None,
    ) -> SegmentationResult:
        """Run preprocessing, segmentation inference, postprocessing, and visual encoding."""
        if self.model is None:
            raise RuntimeError(self.load_error or "Segmentation model is not loaded.")

        used_threshold = float(threshold if threshold is not None else self.default_threshold)
        orig_h, orig_w = image.shape[:2]
        orig_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image

        stacked_3ch, tensor = preprocess_segmentation_image(image, shape=self.image_size)
        logits = self.model(tensor.to(DEVICE))
        prob_low = torch.sigmoid(logits).squeeze().detach().cpu().numpy()

        # Upsample probability map smoothly to original image resolution for crisp contours
        prob_full = cv2.resize(prob_low, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        prob_full = np.clip(prob_full, 0.0, 1.0)

        scale_factor = (orig_h * orig_w) / float(self.image_size[0] * self.image_size[1])
        scaled_min_pixels = max(64, int(round(64 * scale_factor)))

        mask, lesion_count = postprocess_mask(
            prob_full, threshold=used_threshold, min_pixels=scaled_min_pixels
        )
        area_px, area_pct, bbox = compute_lesion_metrics(mask)
        morphology = extract_morphology_features(mask, orig_gray, bbox)

        has_gt = False
        iou_val: Optional[float] = None
        recall_val: Optional[float] = None
        if gt_mask_image is not None:
            gt_gray = (
                cv2.cvtColor(gt_mask_image, cv2.COLOR_RGB2GRAY)
                if gt_mask_image.ndim == 3
                else gt_mask_image
            )
            if gt_gray.shape[:2] != (orig_h, orig_w):
                gt_gray = cv2.resize(gt_gray, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            gt_binary = (gt_gray > 127).astype(np.uint8)
            iou_val, recall_val = compute_segmentation_eval_metrics(mask, gt_binary)
            has_gt = True

        clahe_full = cv2.resize(stacked_3ch[:, :, 2], (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        layers = render_visual_layers(
            gray_base=orig_gray,
            clahe_base=clahe_full,
            mask=mask,
        )

        return SegmentationResult(
            threshold_used=round(used_threshold, 3),
            lesion_count=lesion_count,
            area_pixels=area_px,
            area_ratio_percent=area_pct,
            has_ground_truth=has_gt,
            iou=iou_val,
            recall=recall_val,
            primary_bbox=bbox,
            morphology=morphology,
            **layers,
        )
