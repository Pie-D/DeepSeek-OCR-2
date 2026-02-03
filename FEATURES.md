# Các Chức Năng Hỗ Trợ của DeepSeek-OCR-2

## 📋 Tổng Quan

DeepSeek-OCR-2 là mô hình OCR thế hệ mới với nhiều tính năng mạnh mẽ cho việc nhận dạng và xử lý tài liệu.

---

## 🎯 1. Định Dạng Input Hỗ Trợ

### ✅ Ảnh (Image)
- **JPG/JPEG**: Hỗ trợ đầy đủ
- **PNG**: Hỗ trợ đầy đủ
- **Tự động xử lý EXIF**: Tự động xoay ảnh theo metadata

### ✅ PDF (Multi-page)
- **PDF nhiều trang**: Tự động convert từng trang thành ảnh
- **DPI cao**: Mặc định 144 DPI (có thể tùy chỉnh)
- **Batch processing**: Xử lý nhiều trang song song

### ✅ Batch Processing
- **Thư mục ảnh**: Xử lý toàn bộ ảnh trong thư mục
- **Benchmark evaluation**: Hỗ trợ OmniDocBench v1.5

---

## 📤 2. Định Dạng Output

### ✅ Markdown
- **Structured markdown**: Giữ nguyên layout, cấu trúc
- **Bounding boxes**: Tự động detect và đánh dấu các vùng
- **Image embedding**: Tự động crop và embed ảnh trong document

### ✅ Text (Free OCR)
- **Plain text**: Chỉ extract text, không có layout
- **Clean output**: Text đã được làm sạch

### ✅ Visualization
- **Annotated images**: Ảnh có vẽ bounding boxes
- **Color-coded regions**: Mỗi loại vùng có màu riêng (title, paragraph, image, etc.)

---

## 🔧 3. Các Chế Độ (Modes)

### 📄 Mode 1: Document to Markdown (Có Layout)
**Prompt**: `<image>\n<|grounding|>Convert the document to markdown.`

**Tính năng**:
- ✅ Giữ nguyên cấu trúc document (titles, paragraphs, tables, lists)
- ✅ Detect và đánh dấu các vùng (bounding boxes)
- ✅ Tự động crop và embed ảnh trong document
- ✅ Hỗ trợ tables, formulas, diagrams
- ✅ Output: Markdown có cấu trúc + file ảnh được crop

**Khi nào dùng**:
- Convert PDF/ảnh document sang Markdown
- Cần giữ nguyên layout và cấu trúc
- Cần extract cả text và hình ảnh

**Ví dụ output**:
```markdown
# Title

Paragraph text here...

![Image](images/0.jpg)

## Subtitle

More content...
```

---

### 📝 Mode 2: Free OCR (Chỉ Text)
**Prompt**: `<image>\nFree OCR.`

**Tính năng**:
- ✅ Chỉ extract text thuần
- ✅ Không có layout structure
- ✅ Nhanh hơn (ít xử lý hơn)
- ✅ Output: Plain text

**Khi nào dùng**:
- Chỉ cần text, không quan tâm layout
- OCR đơn giản, nhanh
- Xử lý ảnh chụp text thông thường

**Ví dụ output**:
```
This is the extracted text from the image.
No formatting or structure is preserved.
Just plain text content.
```

---

## 🚀 4. Tính Năng Nâng Cao

### ⚡ Dynamic Resolution
- **Tự động điều chỉnh**: Model tự động quyết định số lượng crops
- **Default**: (0-6)×768×768 + 1×1024×1024
- **Visual tokens**: (0-6)×144 + 256 tokens
- **Tối ưu**: Cân bằng giữa chất lượng và tốc độ

### 🎯 Grounding & Detection
- **Bounding boxes**: Tự động detect các vùng trong document
- **Label types**: 
  - `title`: Tiêu đề
  - `paragraph`: Đoạn văn
  - `image`: Hình ảnh
  - `table`: Bảng
  - `formula`: Công thức
  - Và nhiều loại khác...

### 🖼️ Image Processing
- **Auto cropping**: Tự động crop các ảnh trong document
- **High quality**: Giữ nguyên chất lượng ảnh
- **Embedding**: Tự động embed ảnh vào markdown

### 📊 Table Recognition
- **Table structure**: Nhận diện cấu trúc bảng
- **Cell detection**: Detect từng ô trong bảng
- **Markdown tables**: Convert sang markdown table format

### 🔢 Formula Recognition
- **LaTeX support**: Hỗ trợ công thức toán học
- **Inline & block**: Cả công thức inline và block
- **Complex formulas**: Công thức phức tạp

---

## 🔌 5. Backend Hỗ Trợ

### 🤗 Transformers (Khuyến Nghị cho Test)
**Ưu điểm**:
- ✅ Dễ setup, không cần vLLM
- ✅ Đơn giản, dễ debug
- ✅ Phù hợp cho single image

**Nhược điểm**:
- ⚠️ Chậm hơn vLLM
- ⚠️ Không tối ưu cho batch lớn

**Khi nào dùng**:
- Test nhanh
- Xử lý ảnh đơn lẻ
- Development

---

### ⚡ vLLM (Khuyến Nghị cho Production)
**Ưu điểm**:
- ✅ Nhanh hơn nhiều (batch processing)
- ✅ Hỗ trợ concurrency cao (MAX_CONCURRENCY = 100)
- ✅ Streaming output
- ✅ Tối ưu cho PDF nhiều trang

**Nhược điểm**:
- ⚠️ Setup phức tạp hơn
- ⚠️ Cần CUDA 11.8+ và vLLM wheel

**Khi nào dùng**:
- Production
- Xử lý PDF nhiều trang
- Batch processing lớn
- Cần tốc độ cao

---

## 📦 6. Các Script Có Sẵn

### 🖼️ `run_dpsk_ocr2_image.py` (vLLM)
- **Chức năng**: Xử lý 1 ảnh với streaming output
- **Tính năng**: 
  - Real-time streaming
  - Visualization với bounding boxes
  - Auto crop images

### 📄 `run_dpsk_ocr2_pdf.py` (vLLM)
- **Chức năng**: Xử lý PDF nhiều trang
- **Tính năng**:
  - Multi-page processing
  - High concurrency (100 parallel)
  - Tốc độ tương đương DeepSeek-OCR

### 📊 `run_dpsk_ocr2_eval_batch.py` (vLLM)
- **Chức năng**: Batch evaluation cho benchmarks
- **Tính năng**:
  - Xử lý thư mục ảnh
  - Hỗ trợ OmniDocBench v1.5
  - Batch processing

### 🐍 `run_dpsk_ocr2.py` (Transformers)
- **Chức năng**: Xử lý đơn giản với Transformers
- **Tính năng**:
  - Dễ sử dụng
  - Không cần vLLM
  - Phù hợp test nhanh

### 🎯 `main.py` (Unified Script)
- **Chức năng**: Script tổng hợp, hỗ trợ cả 2 backend
- **Tính năng**:
  - Tự động chọn backend
  - Hỗ trợ cả 2 prompt types
  - Error handling tốt
  - Dễ sử dụng

---

## ⚙️ 7. Cấu Hình Tùy Chỉnh

### 📐 Resolution Settings
```python
BASE_SIZE = 1024      # Base resolution
IMAGE_SIZE = 768      # Image size
CROP_MODE = True      # Enable cropping
MIN_CROPS = 2         # Min number of crops
MAX_CROPS = 6         # Max number of crops
```

### 🚀 Performance Settings
```python
MAX_CONCURRENCY = 100  # Parallel requests (vLLM)
NUM_WORKERS = 64       # Image preprocessing workers
GPU_MEMORY_UTIL = 0.75 # GPU memory usage
```

### 🎨 Output Settings
```python
SAVE_RESULTS = True    # Save markdown files
SAVE_IMAGES = True     # Save cropped images
SAVE_VISUALIZATION = True  # Save annotated images
```

---

## 🎯 8. Use Cases

### ✅ Document Digitization
- Convert PDF/ảnh document sang Markdown
- Giữ nguyên cấu trúc và layout
- Extract cả text và hình ảnh

### ✅ OCR Text Extraction
- Extract text từ ảnh chụp
- Hỗ trợ nhiều ngôn ngữ
- High accuracy

### ✅ Table Extraction
- Extract tables từ document
- Convert sang markdown tables
- Giữ nguyên cấu trúc

### ✅ Formula Recognition
- Nhận diện công thức toán học
- Convert sang LaTeX
- Hỗ trợ công thức phức tạp

### ✅ Batch Processing
- Xử lý hàng loạt document
- Benchmark evaluation
- Production deployment

---

## 📈 9. Performance

### ⚡ Tốc Độ
- **Single image**: ~5-15 giây (tùy độ phức tạp)
- **PDF (vLLM)**: Tương đương DeepSeek-OCR (rất nhanh)
- **Batch**: Hỗ trợ 100 concurrent requests

### 💾 Memory
- **VRAM tối thiểu**: 12GB (Transformers)
- **VRAM khuyến nghị**: 20-24GB (vLLM với batch)
- **RAM**: >= 16GB

### 🎯 Accuracy
- **Text recognition**: Rất cao
- **Layout detection**: Chính xác
- **Table/formula**: Tốt

---

## 🔗 10. Integration

### ✅ Docker Support
- Dockerfile sẵn có
- Docker Compose support
- GPU support trong container

### ✅ Python API
- Dễ dàng integrate vào code
- Hỗ trợ cả Transformers và vLLM
- Flexible configuration

### ✅ Command Line
- Script `main.py` dễ sử dụng
- Hỗ trợ arguments
- Batch processing

---

## 📚 Tóm Tắt

| Tính Năng | Hỗ Trợ | Mô Tả |
|-----------|--------|-------|
| **Input Formats** | ✅ | JPG, PNG, PDF |
| **Output Formats** | ✅ | Markdown, Text |
| **Modes** | ✅ | Document to Markdown, Free OCR |
| **Dynamic Resolution** | ✅ | Tự động điều chỉnh |
| **Grounding** | ✅ | Bounding boxes detection |
| **Image Cropping** | ✅ | Auto crop và embed |
| **Table Recognition** | ✅ | Extract tables |
| **Formula Recognition** | ✅ | LaTeX support |
| **Batch Processing** | ✅ | Multi-page, batch eval |
| **Streaming** | ✅ | Real-time output (vLLM) |
| **Backends** | ✅ | Transformers, vLLM |
| **Docker** | ✅ | Container support |

---

## 💡 Tips

1. **Cho test nhanh**: Dùng `main.py` với Transformers backend
2. **Cho production**: Dùng vLLM với batch processing
3. **Cho PDF**: Dùng `run_dpsk_ocr2_pdf.py` (vLLM)
4. **Cho benchmark**: Dùng `run_dpsk_ocr2_eval_batch.py`
5. **Tối ưu VRAM**: Giảm `MAX_CONCURRENCY` và `IMAGE_SIZE`
