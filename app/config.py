"""Application configuration and model registry paths."""

import os
from pathlib import Path
from dotenv import load_dotenv
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"
PROMPTS_DIR = BASE_DIR / "app" / "prompts"
KNOWLEDGE_DATA_DIR = BASE_DIR / "data"

SYSTEM_PROMPT_PATH = PROMPTS_DIR / "clinical_system_prompt.txt"
KNOWLEDGE_BASE_PATH = PROMPTS_DIR / "breast_cancer_knowledge.txt"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_PRIMARY_MODEL = os.environ.get("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite").strip()

SEGMENTATION_MODEL_PATH = MODELS_DIR / "busi_resnet34_att_unet.pt"
CLASSIFICATION_MODEL_PATH = MODELS_DIR / "busi_effcientnet_v2.pt"

# Kích thước chuẩn mặc định (384x384): bội số của 32, khớp với EfficientNetV2-S và ConvNeXt U-Net.
# Riêng ResNet34-Attention-UNet sẽ tự động ghi đè theo metadata 'image_size' (256x256) lưu trong .pt.
IMAGE_SIZE = (384, 384)

# Ngưỡng nhị phân hóa xác suất sigmoid chuẩn (0.5) áp dụng mặc định cho phân đoạn.
DEFAULT_SEG_THRESHOLD = 0.5

# Diện tích tối thiểu (64 px trên khung 256x256, ~0.1% ảnh) lấy từ hậu xử lý của busi-mammo-unet.ipynb:
# giúp loại bỏ các đốm nhiễu rời rạc ở vùng bóng cản âm mà vẫn giữ được tổn thương nhỏ.
MIN_LESION_PIXELS = 64

# Tỉ lệ diện tích tối thiểu của khối u phụ so với khối u chính (18% = 0.18), lấy từ busi-mammo-unet.ipynb:
# giữ lại tổn thương thứ 2 trong các ca đa khối u BUSI nhưng chặn nhiễu rìa nhỏ hơn 18% khối chính.
SECONDARY_LESION_RATIO = 0.18

# Thứ tự 3 nhãn đầu ra phải khớp tuyệt đối với thứ tự lúc huấn luyện trong busi-efficientnet-v2 (1).ipynb.
CLASSIFICATION_CLASSES = ("benign", "malignant", "normal")

# Mean và Std chuẩn ImageNet-1K dùng cho cả backbone ResNet34 và EfficientNetV2-S pretrained.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Tự động ưu tiên GPU CUDA để tăng tốc suy luận, tự lùi về CPU nếu máy không có GPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
