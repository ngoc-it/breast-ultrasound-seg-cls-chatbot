"""Image decoding and preprocessing pipelines for segmentation and classification."""

from typing import Tuple
import cv2
import numpy as np
import torch
from torchvision import transforms

from app.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into a uint8 grayscale or RGB numpy array."""
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError("Cannot decode uploaded file as a valid image.")
    if decoded.ndim == 3 and decoded.shape[-1] == 4:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_BGRA2BGR)
    if decoded.ndim == 3 and decoded.shape[-1] == 3:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    return _to_uint8(decoded)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize 16-bit or float images safely to uint8 [0, 255]."""
    if image.dtype == np.uint8:
        return image
    values = image.astype(np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("Image contains no finite pixel values.")
    low, high = np.percentile(finite, (1.0, 99.5))
    if high <= low:
        low, high = float(finite.min()), float(finite.max())
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)


def preprocess_segmentation_image(
    image: np.ndarray, shape: Tuple[int, int] = IMAGE_SIZE
) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Create 3-channel ultrasound input [Gray, Bilateral Denoised, CLAHE]
    and normalized tensor [1, 3, H, W] for segmentation.
    """
    if image.ndim == 3 and image.shape[-1] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError(f"Expected grayscale or RGB image, got shape {image.shape}.")

    target_h, target_w = shape
    interp = cv2.INTER_AREA if gray.shape[0] > target_h else cv2.INTER_CUBIC
    gray_resized = cv2.resize(gray, (target_w, target_h), interpolation=interp)
    denoised = cv2.bilateralFilter(gray_resized, d=5, sigmaColor=25, sigmaSpace=25)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(denoised)
    stacked = np.stack([gray_resized, denoised, clahe], axis=-1).astype(np.uint8)

    tensor = torch.from_numpy(stacked).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    normalized = ((tensor - mean) / std).unsqueeze(0)
    return stacked, normalized


def preprocess_classification_image(
    image: np.ndarray,
    shape: Tuple[int, int] = IMAGE_SIZE,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Aspect-preserving resize + black padding + ImageNet normalization for EfficientNetV2-S."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    target_h, target_w = shape
    h, w = gray.shape
    scale = min(target_w / w, target_h / h)
    resized_w = max(1, int(round(w * scale)))
    resized_h = max(1, int(round(h * scale)))
    resized = cv2.resize(
        gray,
        (resized_w, resized_h),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    left = (target_w - resized_w) // 2
    top = (target_h - resized_h) // 2
    canvas[top : top + resized_h, left : left + resized_w] = resized
    rgb_padded = np.repeat(canvas[:, :, np.newaxis], 3, axis=2)

    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return transform(rgb_padded).unsqueeze(0)
