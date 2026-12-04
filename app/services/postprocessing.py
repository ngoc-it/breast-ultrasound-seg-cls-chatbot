"""Morphological mask postprocessing, lesion morphometrics, and image encoding."""

import base64
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, label as cc_label

from app.config import MIN_LESION_PIXELS, SECONDARY_LESION_RATIO
from app.schemas.analysis import LesionBoundingBox


def postprocess_mask(
    prob_2d: np.ndarray,
    threshold: float,
    min_pixels: int = MIN_LESION_PIXELS,
    secondary_ratio: float = SECONDARY_LESION_RATIO,
) -> Tuple[np.ndarray, int]:
    """
    Fill internal holes, remove small speckle artifacts, and retain
    confident secondary lesions for multi-tumor BUSI scans.
    """
    binary = prob_2d >= threshold
    if not binary.any():
        return binary.astype(np.uint8), 0

    binary = binary_fill_holes(binary)
    labeled, num_features = cc_label(binary, structure=np.ones((3, 3), dtype=np.int32))
    if num_features == 0:
        return np.zeros_like(binary, dtype=np.uint8), 0
    if num_features == 1:
        if int(binary.sum()) < min_pixels:
            return np.zeros_like(binary, dtype=np.uint8), 0
        return binary.astype(np.uint8), 1

    components = []
    for comp_id in range(1, num_features + 1):
        comp_mask = labeled == comp_id
        area = int(comp_mask.sum())
        mean_prob = float(prob_2d[comp_mask].mean())
        score = area * (mean_prob ** 2)
        components.append((score, area, mean_prob, comp_id))

    components.sort(reverse=True, key=lambda x: x[0])
    _, best_area, _, best_id = components[0]

    cleaned = np.zeros_like(binary, dtype=bool)
    kept_count = 0
    if best_area >= min_pixels:
        cleaned[labeled == best_id] = True
        kept_count += 1

    for _, area, mean_prob, comp_id in components[1:]:
        if area >= max(min_pixels, int(best_area * secondary_ratio)) and mean_prob >= min(
            0.95, threshold + 0.08
        ):
            cleaned[labeled == comp_id] = True
            kept_count += 1

    return cleaned.astype(np.uint8), kept_count


def compute_lesion_metrics(
    mask: np.ndarray,
) -> Tuple[int, float, Optional[LesionBoundingBox]]:
    """Compute lesion pixel area, area percentage, and primary bounding box."""
    area_pixels = int(mask.sum())
    total_pixels = int(mask.shape[0] * mask.shape[1])
    area_ratio = round((area_pixels / total_pixels) * 100.0, 2) if total_pixels > 0 else 0.0

    if area_pixels == 0:
        return 0, 0.0, None

    ys, xs = np.where(mask > 0)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    width = max(1, x_max - x_min + 1)
    height = max(1, y_max - y_min + 1)
    bbox = LesionBoundingBox(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        width=width,
        height=height,
        aspect_ratio_hw=round(height / width, 2),
    )
    return area_pixels, area_ratio, bbox


def compute_segmentation_eval_metrics(
    pred_mask: np.ndarray, gt_mask: np.ndarray
) -> Tuple[float, float]:
    """Compute IoU and Recall (Sensitivity) against ground truth mask."""
    pred_b = pred_mask > 0
    gt_b = gt_mask > 0

    intersection = int(np.logical_and(pred_b, gt_b).sum())
    union = int(np.logical_or(pred_b, gt_b).sum())
    gt_sum = int(gt_b.sum())

    iou = 1.0 if union == 0 else intersection / union
    recall = 1.0 if gt_sum == 0 else intersection / gt_sum

    return round(float(iou), 4), round(float(recall), 4)


def encode_png_b64(rgb_or_gray: np.ndarray) -> str:
    """Encode an image array as a base64 PNG data URI."""
    if rgb_or_gray.ndim == 3:
        bgr = cv2.cvtColor(rgb_or_gray, cv2.COLOR_RGB2BGR)
    else:
        bgr = rgb_or_gray
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG output.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_visual_layers(
    gray_base: np.ndarray, clahe_base: np.ndarray, mask: np.ndarray
) -> Dict[str, str]:
    """Render base64 PNG layers at original resolution with anti-aliased contours."""
    base_rgb = np.repeat(gray_base[:, :, np.newaxis], 3, axis=2)
    h, w = gray_base.shape[:2]

    # Medical cyan-teal overlay for high contrast on grayscale ultrasound
    overlay = base_rgb.copy().astype(np.float32)
    mask_bool = mask > 0
    tint = np.array([34.0, 211.0, 238.0], dtype=np.float32)
    overlay[mask_bool] = overlay[mask_bool] * 0.58 + tint * 0.42
    overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)

    contour_img = base_rgb.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    thickness = max(1, min(3, int(round(min(h, w) / 280))))
    cv2.drawContours(contour_img, contours, -1, (34, 211, 238), thickness, lineType=cv2.LINE_AA)

    clahe_rgb = np.repeat(clahe_base[:, :, np.newaxis], 3, axis=2)
    mask_vis = (mask * 255).astype(np.uint8)

    return {
        "original_image_b64": encode_png_b64(base_rgb),
        "preprocessed_image_b64": encode_png_b64(clahe_rgb),
        "overlay_image_b64": encode_png_b64(overlay_u8),
        "contour_image_b64": encode_png_b64(contour_img),
        "mask_image_b64": encode_png_b64(mask_vis),
    }
