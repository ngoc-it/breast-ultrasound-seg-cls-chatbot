# Đặc tả Chức năng & Hướng dẫn Triển khai Hệ thống Web Hỗ trợ Chẩn đoán Siêu âm Tuyến vú

Tài liệu này mô tả toàn bộ kiến trúc, chức năng chi tiết, giao thức API và quy trình cài đặt – vận hành ứng dụng web **Hỗ Trợ Chẩn Đoán Siêu Âm Vú** (phân đoạn tổn thương, phân loại bệnh lý, tư vấn lâm sàng AI và xuất phiếu kết quả PDF).

---

## 1. Tổng quan hệ thống

Ứng dụng được thiết kế theo mô hình **Client–Server**, kết hợp 2 mô hình học sâu thị giác máy tính (PyTorch) với trợ lý ngôn ngữ lớn (Gemini API) và bộ tri thức y khoa chuẩn hóa trong thư mục `data/`.

- **Backend:** Python 3.12, FastAPI, Uvicorn, PyTorch (`2.6.0+cu124`), OpenCV, SciPy, Pillow, `fpdf2`, `httpx`.
- **Frontend:** HTML5, CSS3, JavaScript ES-Modules thuần (không dùng framework đóng gói), bộ icon Lucide lưu cục bộ.
- **Đối tượng phục vụ:** Bác sĩ chẩn đoán hình ảnh / nhân viên y tế (hỗ trợ khoanh vùng, định lượng hình thái và đối chiếu cơ sở nhận định) và bệnh nhân (tra cứu giải thích dễ hiểu).

---

## 2. Cấu trúc thư mục dự án

```text
ChatBot/
├── app/
│   ├── main.py                              # Điểm khởi chạy FastAPI, mount /static, /favicon.ico, no-store cache
│   ├── config.py                            # Đường dẫn mô hình, hằng số ngưỡng 0.5, cấu hình .env & Gemini
│   ├── api/
│   │   └── routes.py                        # Các endpoint /api/health, /api/analyze, /api/chat, /api/export-pdf
│   ├── models_arch/
│   │   ├── resnet34_att_unet.py             # Kiến trúc ResNet34-Attention-UNet cho phân đoạn
│   │   └── efficientnetv2_cls.py            # Kiến trúc EfficientNetV2-S cho phân loại 3 lớp
│   ├── schemas/
│   │   └── analysis.py                      # Các Pydantic schema cho request/response
│   ├── services/
│   │   ├── preprocessing.py                 # Giải mã ảnh, tiền xử lý 3 kênh & resize-pad phân loại
│   │   ├── postprocessing.py                # Hậu xử lý mask, đo tỉ lệ, trích xuất 5 đặc trưng hình thái, vẽ lớp phủ
│   │   ├── segmentation_service.py          # Nạp trọng số & suy luận phân đoạn
│   │   ├── classification_service.py        # Nạp trọng số & suy luận phân loại 3 lớp
│   │   ├── chat_service.py                  # Trợ lý AI (Gemini + fallback) & nạp tri thức từ data/*.txt
│   │   └── pdf_service.py                   # Tạo phiếu kết quả PDF khổ A4 chuẩn bệnh viện
│   └── prompts/
│       └── clinical_system_prompt.txt       # Bộ ràng buộc văn phong, chuyên môn và định dạng JSON của Chatbot
├── data/                                    # Kho tri thức chuyên khoa K vú (nạp động bởi load_knowledge_data)
│   ├── 01_tong_quan_va_dich_te_k_vu.txt
│   ├── 02_sieu_am_b_mode_va_acr_birads.txt
│   ├── 03_phan_biet_benh_ly_lanh_ac_busi.txt
│   ├── 04_can_lam_sang_va_sinh_thiet.txt
│   └── 05_huong_dan_ket_hop_2_mo_hinh.txt
├── frontend/
│   ├── index.html                           # Giao diện chia 2 cột (Trạm xem ảnh + Trợ lý chat)
│   ├── favicon.svg                          # Biểu tượng tab trình duyệt
│   ├── css/
│   │   ├── variables.css                    # Biến màu cho chế độ Sáng (mặc định) và Tối
│   │   ├── layout.css                       # Bố cục split-pane responsive
│   │   └── components.css                   # Style cho viewer, bảng chỉ số, khung chat, nút gợi ý
│   ├── js/
│   │   ├── api.js                           # Hàm gọi /api/analyze, /api/chat, /api/export-pdf
│   │   ├── viewer.js                        # Chuyển đổi 3 lớp ảnh, độ đậm lớp phủ, phóng to/thu nhỏ
│   │   ├── metrics.js                       # Hiển thị chỉ số phân đoạn, 5 đặc trưng hình thái & phân loại
│   │   ├── chat.js                          # Hiển thị luồng tin nhắn, hiệu ứng "..." đang nhập, 3 nút gợi ý dọc
│   │   └── main.js                          # Điều phối upload, kéo-thả, sự kiện chat, xuất PDF và đổi giao diện
│   └── vendor/
│       └── lucide.min.js                    # Thư viện icon Lucide cục bộ (không phụ thuộc mạng)
├── models/
│   ├── busi_resnet34_att_unet.pt            # Trọng số phân đoạn (256x256)
│   └── busi_effcientnet_v2.pt               # Trọng số phân loại (384x384)
├── tests/
│   └── test_api_and_models.py               # Bộ 6 test kiểm tra tự động (pytest)
├── .env.example                             # Mẫu cấu hình biến môi trường
├── .gitignore                               # Loại trừ .venv/, .env, .agent/, .agents/, AGENTS.md
├── requirements.txt                         # Danh sách thư viện Python cần cài đặt
└── PROJECT_MAP.md                           # Sơ đồ kiến trúc ngắn gọn của dự án
```

---

## 3. Mô tả chi tiết các chức năng

### 3.1. Phân đoạn tổn thương & Trích xuất đặc trưng (`SegmentationService`)
- **Đầu vào:** Ảnh siêu âm tuyến vú (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`).
- **Tiền xử lý (`preprocessing.py`):** Chuyển ảnh về mức xám, co giãn về `256×256` và tạo ảnh 3 kênh `[Ảnh xám gốc, Lọc song phương Bilateral (d=5), CLAHE (clipLimit=1.5)]`, chuẩn hóa ImageNet.
- **Suy luận & Nội suy:** Chạy qua `ResNet34AttentionUNet`, nội suy bản đồ xác suất (`INTER_CUBIC`) ngược về đúng kích thước gốc `(W × H)` của ảnh tải lên và cắt ngưỡng cố định **`0.5`** (`DEFAULT_SEG_THRESHOLD = 0.5`).
- **Hậu xử lý (`postprocessing.py`):**
  - Lấp lỗ rỗng (`binary_fill_holes`) và lọc bỏ đốm nhiễu rời rạc (`MIN_LESION_PIXELS = 64` quy đổi theo tỷ lệ ảnh gốc; giữ tổn thương phụ nếu đạt >= `18%` diện tích khối chính).
  - Tạo 3 lớp ảnh hiển thị ở độ phân giải gốc: **Lớp phủ** (màu xanh ngọc bán trong suốt), **Đường viền** (vẽ khử răng cưa `cv2.LINE_AA`) và **Ảnh gốc**.
- **Đo đạc hình thái & âm học (`extract_morphology_features`):**
  - Tính **Số vùng nghi ngờ**, **Diện tích tổn thương (%)**, **Tỉ lệ Cao / Rộng** (`height / width` của hộp bao vùng chính).
  - Tính động 5 đặc trưng theo từng ảnh tải lên:
    1. **Hướng kích thước:** `Bề rộng lớn hơn chiều cao` (`< 1.0`), `Chiều cao lớn hơn bề rộng` (`> 1.0`), hoặc `Chiều cao bằng bề rộng` (`= 1.0`). (Không dùng để cố định lành/ác tính.)
    2. **Đường bờ:** Dựa vào độ đặc bao lồi (`solidity`) và độ tròn (`circularity`).
    3. **Độ hồi âm:** So sánh độ sáng trung bình bên trong vùng khoanh với vòng mô xung quanh.
    4. **Cấu trúc bên trong:** Độ lệch chuẩn mức xám bên trong vùng khoanh (`đồng nhất` / `không đồng nhất`).
    5. **Hiệu ứng âm phía sau:** So sánh vùng ngay dưới khối u với mô hai bên ở cùng độ sâu (`bóng cản âm` / `tăng âm` / `không thay đổi rõ rệt`).

### 3.2. Phân loại bệnh lý 3 nhóm (`ClassificationService`)
- **Tiền xử lý:** Co giãn giữ nguyên tỷ lệ khung hình kết hợp đệm viền đen (`resize and pad`) về `384×384`, chuẩn hóa ImageNet.
- **Suy luận:** Chạy qua `EfficientNetV2-S` (`busi_effcientnet_v2.pt`), xuất xác suất Softmax cho 3 lớp: **Lành tính (`benign`)**, **Ác tính (`malignant`)** và **Bình thường (`normal`)**, kèm mức độ đánh giá nguy cơ tương ứng (`RISK_LEVEL_MAP`).
- **Cơ chế an toàn:** Nếu thiếu tệp `.pt` phân loại, hệ thống tự trả trạng thái `pending_model` và vẫn cho phép nhánh phân đoạn hoạt động bình thường.

### 3.3. Trợ lý hỏi đáp lâm sàng AI (`ChatService`)
- **Nạp tri thức động:** Mỗi lượt hỏi, `load_knowledge_data()` tự động đọc và gộp toàn bộ 5 tệp `data/*.txt` (chứa kiến thức từ GLOBOCAN 2022, ACR BI-RADS 5th Edition, BUSI Al-Dhabyani et al. 2020, Balleyguier et al. 2013, hướng dẫn sinh thiết lõi kim) kết hợp với bộ ràng buộc trong `app/prompts/clinical_system_prompt.txt`.
- **Chiến lược gọi mô hình & Dự phòng 5 tầng:**
  1. `gemini-3.5-flash-lite` (chính, `500 RPD`, `15 RPM`).
  2. `gemini-3.1-flash-lite` (dự phòng 1, `500 RPD`, `thinkingBudget=0`).
  3. `gemini-3-flash-preview` (dự phòng 2, `20 RPD`, `5 RPM`).
  4. `gemini-3.6-flash` (dự phòng 3, `20 RPD`, `5 RPM`).
  5. `_rule_grounded_response` (dự phòng cục bộ khi mất mạng, quá tải hoặc hết quota; hỗ trợ 8 nhóm chủ đề từ khóa chuyên môn và tóm tắt theo ca ảnh).
  - Thời gian chờ tối đa mỗi lượt gọi là **`15.0s`**; chỉ mô hình chính có **1 lần tự thử lại sau `0.8s`** khi gặp `HTTP 503`, các mô hình dự phòng chuyển tiếp ngay lập tức.
- **Ràng buộc chất lượng câu trả lời:**
  - Trả lời trực diện câu hỏi (không lặp lại máy móc số liệu ảnh nếu người dùng đang hỏi kiến thức chung).
  - Đối chiếu 5 đặc trưng hình thái thực tế với lý thuyết ung thư vú khi giải thích ca bệnh.
  - Thuần Việt chuẩn y khoa (cấm từ tiếng Anh kỹ thuật lập trình/thuật toán), không tự gán mã BI-RADS chính thức, từ chối câu hỏi ngoài chuyên môn tuyến vú.
  - Ghi nhớ 6 lượt hội thoại gần nhất (`history`) và tự sinh 3 câu hỏi gợi ý tiếp theo (`suggested_questions`).

### 3.4. Giao diện Trạm đọc ảnh & Tương tác (`frontend/`)
- **Khung xem ảnh (Cột trái):** Hỗ trợ kéo-thả hoặc chọn tệp từ máy; chuyển nhanh 3 lớp (`Lớp phủ`, `Đường viền`, `Ảnh gốc`), thanh trượt `Độ đậm lớp phủ` (`0–100%`), phóng to/thu nhỏ (`75%–250%`), nút chuyển giao diện **Sáng** (mặc định) / **Tối**.
- **Bảng chỉ số (Dưới khung ảnh):** Hiển thị gọn `Số vùng nghi ngờ`, `Diện tích tổn thương (%)`, `Tỉ lệ Cao / Rộng` (không hiển thị số pixel thô), tóm tắt 5 đặc trưng hình thái, và kết quả phân loại 3 lớp.
- **Khung hỏi đáp (Cột phải):** Thanh ghim tóm tắt ca đang mở, luồng hội thoại có cấu trúc, hiệu ứng đang nhập `...`, 3 nút câu hỏi gợi ý xếp dọc, và thanh miễn trừ trách nhiệm y khoa.

### 3.5. Xuất phiếu kết quả PDF chuẩn bệnh viện (`PdfService`)
- Kích hoạt qua nút **`Xuất PDF`** sau khi đã phân tích ảnh, tải xuống tệp `phieu-ket-qua-sieu-am-vu.pdf` khổ A4 gồm:
  1. Tiêu đề hành chính, mã phiếu (`US-YYYYMMDD-HHMMSS`) và ngày giờ thực hiện.
  2. Thông tin kỹ thuật (kích thước ảnh, ghi chú nếu có).
  3. Hai ảnh đối chiếu song song: *Ảnh siêu âm gốc* và *Ảnh khoanh vùng* (theo lớp `Lớp phủ` hoặc `Đường viền` đang chọn).
  4. Bảng kết quả định lượng, phân loại 3 nhóm (không hiển thị pixel) và hàng `Đặc trưng hình thái & âm học`.
  5. Phần nhận định & khuyến nghị lâm sàng (lấy từ lượt trả lời AI mới nhất nếu đã hỏi, hoặc tự động tóm tắt).
  6. Miễn trừ y khoa và khung chữ ký *Bác sĩ đọc kết quả*.

---

## 4. Đặc tả các API Endpoints

| Method | Đường dẫn | Đầu vào | Đầu ra |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | — | Trang web giao diện chính (`frontend/index.html`) |
| `GET` | `/favicon.ico` | — | Biểu tượng SVG (`frontend/favicon.svg`) |
| `GET` | `/api/health` | — | JSON `HealthResponse` (trạng thái nạp 2 mô hình và thiết bị `cuda`/`cpu`) |
| `POST` | `/api/analyze` | `multipart/form-data`: `file` (ảnh), `threshold` (tùy chọn, mặc định `0.5`), `gt_mask` (tùy chọn) | JSON `AnalyzeResponse` (ảnh các lớp base64, chỉ số, `morphology`, `classification`) |
| `POST` | `/api/chat` | JSON `ChatRequest`: `question`, `analysis_context`, `history` | JSON `ChatResponse` (`mode`, `answer_sections`, `suggested_questions`, `disclaimer`) |
| `POST` | `/api/export-pdf` | JSON `PdfReportRequest`: `analysis_context`, `chat_sections`, `preferred_layer` | File nhị phân `application/pdf` (`phieu-ket-qua-sieu-am-vu.pdf`) |

---

## 5. Hướng dẫn cài đặt và triển khai

### 5.1. Yêu cầu môi trường
- Hệ điều hành: **Windows 10/11** (tính năng PDF hiện dùng font hệ thống tại `C:\Windows\Fonts\arial.ttf`).
- Python: **3.10 – 3.12**.
- GPU NVIDIA CUDA (tùy chọn; hệ thống tự động chạy trên CPU nếu không có GPU).

### 5.2. Các bước cài đặt từ đầu (PowerShell)

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv

# 2. Cài đặt thư viện (nếu dùng GPU NVIDIA CUDA 12.4)
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\pip.exe install -r requirements.txt

# 3. Tạo tệp cấu hình .env từ mẫu và điền GEMINI_API_KEY
copy .env.example .env
```

Mở `.env` và điền API key lấy từ Google AI Studio:
```env
GEMINI_API_KEY=your_google_ai_studio_api_key_here
GEMINI_PRIMARY_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-3.1-flash-lite
```

### 5.3. Đảm bảo tệp trọng số trong `models/`
- `models/busi_resnet34_att_unet.pt`
- `models/busi_effcientnet_v2.pt`

### 5.4. Chạy kiểm thử tự động & Khởi động ứng dụng

```powershell
# Chạy toàn bộ bộ kiểm thử (6 kịch bản)
.\.venv\Scripts\python.exe -m pytest -v tests/test_api_and_models.py

# Khởi động web server cục bộ (chỉ máy hiện tại)
.\.venv\Scripts\uvicorn.exe app.main:app --reload

# Hoặc mở cho nhiều thiết bị truy cập cùng mạng Wi-Fi / LAN
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000
```

Sau khi terminal hiển thị `Application startup complete`, mở trình duyệt tại **`http://127.0.0.1:8000`** (hoặc `http://<IPv4-máy-chủ>:8000` trên các thiết bị cùng Wi-Fi).

---

## 6. Lưu ý vận hành & Bảo mật
- **Không tải tệp `.env` lên GitHub:** Tệp `.gitignore` đã cấu hình sẵn loại trừ `.env` và `.venv/`.
- **Giới hạn miễn phí Gemini API:** Gói Free Tier cho phép `15 câu/phút` và `500 câu/ngày` trên mỗi model Flash Lite (mỗi lượt hỏi tốn ~800–1.500 tokens trong hạn mức `250.000 token/phút`).
- **Tùy chỉnh tri thức & văn phong:** Có thể chỉnh sửa trực tiếp các tệp `.txt` trong `data/` và `app/prompts/clinical_system_prompt.txt`, hệ thống tự động áp dụng ngay ở lượt hỏi tiếp theo mà không cần khởi động lại server.
