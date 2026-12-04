"""FastAPI application entry point serving API routes and static frontend."""

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import FRONTEND_DIR

app = FastAPI(
    title="BUSI Breast Ultrasound Clinical Assistant",
    version="0.1.0",
    description="Segmentation, classification, and clinical Q&A workstation for breast ultrasound.",
)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    """Prevent stale frontend HTML/JS/CSS caching during local development."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response

app.include_router(api_router)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the clinical workstation web interface."""
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> FileResponse:
    """Serve local SVG favicon to prevent 404 requests."""
    return FileResponse(str(FRONTEND_DIR / "favicon.svg"), media_type="image/svg+xml")
