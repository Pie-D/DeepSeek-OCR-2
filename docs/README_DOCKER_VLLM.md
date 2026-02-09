# Docker - DeepSeek-OCR2 vLLM

Hướng dẫn test các tính năng vLLM qua Docker.

## Tổng quan

| File | Tính năng | Script | Input | Output |
|------|-----------|--------|-------|--------|
| `docker-compose.vllm.image.yml` | 1 ảnh + streaming + bbox | `run_dpsk_ocr2_image.py` | File ảnh | Markdown + ảnh crop + visualization |
| `docker-compose.vllm.pdf.yml` | PDF nhiều trang | `run_dpsk_ocr2_pdf.py` | File PDF | Markdown + layout PDF |
| `docker-compose.vllm.eval_batch.yml` | Batch thư mục ảnh | `run_dpsk_ocr2_eval_batch.py` | Thư mục ảnh | Markdown cho từng ảnh |
| `docker-compose.vllm.yml` | Tất cả (dùng profile) | - | - | - |

## Build image

```bash
docker-compose -f docker-compose.vllm.yml build
```

## 1. Test Image (1 ảnh + streaming)

```bash
# Đặt ảnh vào ./images/image.png (hoặc sửa INPUT_PATH trong compose)
mkdir -p images output_vllm_image
cp /đường/dẫn/ảnh.png images/image.png

docker-compose -f docker-compose.vllm.image.yml up
# Hoặc: docker-compose -f docker-compose.vllm.yml --profile image up
```

Kết quả: `./output_vllm_image/result.mmd`, `result_with_boxes.jpg`, `images/` (ảnh crop).

**Override tên file ảnh:**
```bash
docker-compose -f docker-compose.vllm.image.yml run -e INPUT_PATH=/app/input/myfile.jpg ocr-vllm-image
```

## 2. Test PDF (nhiều trang)

```bash
mkdir -p pdfs output_vllm_pdf
cp /đường/dẫn/document.pdf pdfs/document.pdf

# Sửa INPUT_PATH trong compose nếu tên file khác document.pdf
docker-compose -f docker-compose.vllm.pdf.yml up
```

Kết quả: `./output_vllm_pdf/*.mmd`, `*_layouts.pdf`, `images/`.

## 3. Test Batch (thư mục ảnh)

```bash
mkdir -p batch_images output_vllm_eval
cp /đường/dẫn/ảnh/* batch_images/

docker-compose -f docker-compose.vllm.eval_batch.yml up
```

Kết quả: `./output_vllm_eval/*.md` cho mỗi ảnh.

## Biến môi trường

| Biến | Mặc định | Mô tả |
|------|----------|-------|
| `INPUT_PATH` | Khác nhau theo service | Đường dẫn ảnh/PDF/thư mục trong container |
| `OUTPUT_PATH` | `/app/output` | Thư mục output trong container |
| `PROMPT` | `<image>\n<|grounding|>Convert...` | Document to Markdown |
| | `<image>\nFree OCR.` | Chỉ extract text |
| `MAX_CONCURRENCY` | 50 (PDF/Eval) | Giảm nếu OOM |
| `NUM_WORKERS` | 32 | Workers xử lý ảnh |
| `HF_HOME` | `/app/models/.cache/huggingface` | Cache model |

## Lưu ý

- **vLLM cu118**: Image build với CUDA 11.8. Cần GPU NVIDIA.
- **Model cache**: Mount `~/.models_cache` để không tải lại model mỗi lần.
- **OOM**: Giảm `MAX_CONCURRENCY` (vd: 20) trong env.
