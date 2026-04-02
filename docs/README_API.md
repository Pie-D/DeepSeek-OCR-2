# DeepSeek-OCR2 API

REST API thống nhất cho OCR: ảnh đơn, PDF, batch.

## Endpoints

| Method | Path | Mô tả |
|--------|------|-------|
| GET | `/health` | Health check |
| POST | `/ocr/image` | OCR 1 ảnh |
| POST | `/ocr/pdf` | OCR PDF nhiều trang |
| POST | `/ocr/batch` | OCR nhiều ảnh |

## Chạy bằng Docker

```bash
# Build và chạy
docker-compose -f docker-compose.api.yml up -d

# API: http://localhost:8000
# Docs: http://localhost:8000/docs
```

## Chạy local (có GPU + vLLM)

```bash
# Cài đặt
pip install -r requirements-api.txt
# + cài vLLM cu118 (xem README_DOCKER_VLLM.md)

# Chạy API
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Hoặc CLI
python main.py serve --port 8000
```

## Ví dụ gọi API

### OCR ảnh
```bash
curl -X POST "http://localhost:8000/ocr/image" \
  -F "file=@image.png" \
  -F "prompt=document"   # hoặc "free" cho chỉ text
  -F "return_visualization=false" # hoặc bằng true để lấy 
  -F "return_cropped=false" 
```

### OCR PDF
```bash
curl -X POST "http://localhost:8000/ocr/pdf" \
  -F "file=@document.pdf"
```

### OCR batch
```bash
curl -X POST "http://localhost:8000/ocr/batch" \
  -F "files=@img1.jpg" \
  -F "files=@img2.png"
```

## CLI

```bash
python main.py image ./image.png -o ./out
python main.py pdf ./doc.pdf -o ./out
python main.py batch ./images_folder -o ./out
python main.py serve --port 8000
```
