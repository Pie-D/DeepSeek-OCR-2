"""
DeepSeek-OCR2 FastAPI - REST API cho OCR
Chạy: uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
import sys
from pathlib import Path
# Đảm bảo project root trong path
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from pydantic import BaseModel

try:
    from api.ocr_service import init_engine, ocr_image, ocr_pdf, ocr_batch, PROMPT_DEFAULT, PROMPT_FREE_OCR
except ImportError:
    from ocr_service import init_engine, ocr_image, ocr_pdf, ocr_batch, PROMPT_DEFAULT, PROMPT_FREE_OCR


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model khi startup."""
    init_engine()
    yield
    # cleanup nếu cần


app = FastAPI(
    title="DeepSeek-OCR2 API",
    description="OCR API: ảnh đơn, PDF, batch. Hỗ trợ Document-to-Markdown và Free OCR.",
    version="1.0.0",
    lifespan=lifespan,
)


class OCRImageResponse(BaseModel):
    markdown: str
    markdown_raw: Optional[str] = None
    visualization_base64: Optional[str] = None
    cropped_base64: Optional[list] = None


class OCRPDFResponse(BaseModel):
    markdown: str
    pages: list = None
    layout_pdf_base64: Optional[str] = None
    cropped_by_page: Optional[list] = None


class OCRBatchItem(BaseModel):
    index: int
    markdown: str


class OCRBatchResponse(BaseModel):
    results: list[OCRBatchItem]


# --- Endpoints ---

@app.get("/health")
async def health():
    """Health check."""
    return {"status": "ok", "service": "deepseek-ocr2"}


@app.post("/ocr/image", response_model=OCRImageResponse)
async def ocr_single_image(
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(None),
    return_visualization: bool = Form(True),
    return_cropped: bool = Form(True),
):
    """
    OCR 1 ảnh (JPG, PNG, ...).
    - prompt: `document` (markdown + layout) hoặc `free` (chỉ text). Mặc định: document.
    """
    try:
        data = await file.read()
        p = prompt
        if prompt and prompt.strip().lower() == "free":
            p = PROMPT_FREE_OCR
        elif not p:
            p = PROMPT_DEFAULT
        result = ocr_image(
            data,
            prompt=p,
            return_visualization=return_visualization,
            return_cropped=return_cropped,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ocr/pdf", response_model=OCRPDFResponse)
async def ocr_pdf_endpoint(
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(None),
    return_layout_pdf_base64: bool = Form(False),
    return_page: bool = Form(False),
):
    """OCR PDF nhiều trang."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File phải là PDF")
    try:
        data = await file.read()
        p = PROMPT_FREE_OCR if (prompt or "").strip().lower() == "free" else (prompt or PROMPT_DEFAULT)
        result = ocr_pdf(data, prompt=p, return_layout_pdf_base64=return_layout_pdf_base64, return_page=return_page)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ocr/batch", response_model=OCRBatchResponse)
async def ocr_batch_endpoint(
    files: list[UploadFile] = File(...),
    prompt: Optional[str] = Form(None),
):
    """OCR nhiều ảnh (logic giống eval_batch - full batch)."""
    if not files:
        raise HTTPException(status_code=400, detail="Cần ít nhất 1 file ảnh")
    try:
        images = []
        for f in files:
            data = await f.read()
            images.append(data)
        p = PROMPT_FREE_OCR if (prompt or "").strip().lower() == "free" else (prompt or PROMPT_DEFAULT)
        results = ocr_batch(images, prompt=p)
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Run ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
