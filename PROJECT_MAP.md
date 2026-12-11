# Project Map: BUSI Breast Ultrasound Clinical Workstation

## Stack & Environment
- **Backend**: Python 3.12, FastAPI, PyTorch 2.6 (`cu124`), OpenCV, SciPy
- **Frontend**: Modular HTML/CSS/ES-Modules (`frontend/`), Lucide icons
- **Virtual Env**: `.venv\` (run with `.\.venv\Scripts\python.exe`)

## Directory Layout
- `models/`: Trained checkpoints (`.pt`)
  - `models/busi_resnet34_att_unet.pt` (active segmentation model, `256x256`, `threshold=0.34`)
  - `models/busi_effcientnet_v2.pt` (active classification model, `384x384`, 3 classes)
- `app/`: FastAPI backend
  - `app/main.py`: FastAPI entry point & static mount
  - `app/config.py`: Paths, constants, device selection
  - `app/api/routes.py`: `/api/health`, `/api/analyze`, `/api/chat`, `/api/export-pdf`
  - `app/models_arch/`: `resnet34_att_unet.py`, `efficientnetv2_cls.py`
  - `app/services/`: `preprocessing.py`, `postprocessing.py`, `segmentation_service.py`, `classification_service.py`, `chat_service.py`, `pdf_service.py`
  - `app/prompts/`: `clinical_system_prompt.txt`, `breast_cancer_knowledge.txt`
- `data/`: Domain `.txt` knowledge files (`01_*.txt` to `05_*.txt`) merged by `load_knowledge_data()`
  - `app/schemas/analysis.py`: Pydantic request/response models
- `frontend/`: Separated clinical workstation UI
  - `frontend/index.html`, `frontend/css/{variables,layout,components}.css`
  - `frontend/js/{api,viewer,metrics,chat,main}.js`
- `tests/test_api_and_models.py`: Endpoint & model loading tests
