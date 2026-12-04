# Breast Ultrasound Segmentation, Classification & Clinical Chatbot

Ứng dụng web hỗ trợ phân tích ảnh siêu âm tuyến vú (tập dữ liệu BUSI), kết hợp 3 thành phần:

1. **Phân đoạn tổn thương (Segmentation):** `ResNet34-Attention-UNet` (`models/busi_resnet34_att_unet.pt`) khoanh vùng bất thường, lọc nhiễu hình thái học và đo tỉ lệ diện tích, kích thước hộp bao.
2. **Phân loại lành / ác tính (Classification):** `EfficientNetV2-S` (`models/busi_effcientnet_v2.pt`) phân loại 3 nhóm `benign`, `malignant`, `normal`.
3. **Trợ lý hỏi đáp lâm sàng (Clinical Chatbot):** Tích hợp `Gemini 3.5 Flash Lite` (dự phòng `Gemma 4 31B` và bộ trả lời cục bộ), giải thích kết quả bám sát số liệu của 2 mô hình và trả lời câu hỏi chuyên môn tuyến vú bằng tiếng Việt.

## Cấu trúc thư mục

- `app/`: Backend FastAPI (`api/`, `models_arch/`, `services/`, `schemas/`).
- `frontend/`: Giao diện trạm đọc ảnh tách biệt (`index.html`, `css/`, `js/`, `vendor/`).
- `models/`: Trọng số PyTorch (`.pt`).
- `tests/`: Bộ kiểm thử API & mô hình (`pytest`).
- `busi-mammo-unet.ipynb`, `busi-efficientnet-v2 (1).ipynb`: Notebook huấn luyện mô hình.

## Cài đặt & Chạy cục bộ

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
copy .env.example .env
# Điền GEMINI_API_KEY của bạn vào file .env
.\.venv\Scripts\uvicorn.exe app.main:app --reload
```

Mở trình duyệt tại `http://127.0.0.1:8000`.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/test_api_and_models.py
```

> Lưu ý: Công cụ phục vụ mục đích nghiên cứu và tham khảo học thuật, không thay thế chẩn đoán của bác sĩ chuyên khoa.
