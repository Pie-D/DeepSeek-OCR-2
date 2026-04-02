"""
DeepSeek-OCR2 - Unified OCR Service
Hợp nhất logic từ run_dpsk_ocr2_image, run_dpsk_ocr2_pdf, run_dpsk_ocr2_eval_batch
"""
import io
import os
import re
import sys
import base64
import tempfile
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

import torch
import fitz
import img2pdf
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ExifTags

# Thêm đường dẫn vLLM vào sys.path
_VLLM_DIR = Path(__file__).resolve().parent.parent / "DeepSeek-OCR2-master" / "DeepSeek-OCR2-vllm"
if str(_VLLM_DIR) not in sys.path:
    sys.path.insert(0, str(_VLLM_DIR))

if torch.version.cuda == "11.8":
    os.environ["TRITON_PTXAS_PATH"] = "/usr/local/cuda-11.8/bin/ptxas"
os.environ["VLLM_USE_V1"] = "0"

from vllm import LLM, SamplingParams
from vllm.model_executor.models.registry import ModelRegistry
from deepseek_ocr2 import DeepseekOCR2ForCausalLM
from process.ngram_norepeat import NoRepeatNGramLogitsProcessor
from process.image_process import DeepseekOCR2Processor

ModelRegistry.register_model("DeepseekOCR2ForCausalLM", DeepseekOCR2ForCausalLM)


# --- Cấu hình ---
MODEL_PATH = os.environ.get("MODEL_PATH", "deepseek-ai/DeepSeek-OCR-2")
CROP_MODE = True
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "50"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "32"))
PROMPT_DEFAULT = "<image>\n<|grounding|>Convert the document to markdown."
PROMPT_FREE_OCR = "<image>\nFree OCR."

# Singleton
_llm: Optional[LLM] = None
_processor: Optional[DeepseekOCR2Processor] = None
_sampling_params = None


def _get_processor():
    global _processor
    if _processor is None:
        _processor = DeepseekOCR2Processor()
    return _processor


def init_engine():
    """Khởi tạo vLLM engine (gọi 1 lần khi startup)."""
    global _llm, _sampling_params
    if _llm is not None:
        return
    print("Loading DeepSeek-OCR2 model...")
    _llm = LLM(
        model=MODEL_PATH,
        hf_overrides={"architectures": ["DeepseekOCR2ForCausalLM"]},
        block_size=256,
        enforce_eager=False,
        trust_remote_code=True,
        max_model_len=8192,
        swap_space=0,
        max_num_seqs=MAX_CONCURRENCY,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.5,
        disable_mm_preprocessor_cache=True,
    )
    logits_processors = [
        NoRepeatNGramLogitsProcessor(
            ngram_size=20, window_size=50, whitelist_token_ids={128821, 128822}
        )
    ]
    _sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=8192,
        logits_processors=logits_processors,
        skip_special_tokens=False,
        include_stop_str_in_output=True,
    )
    print("Model loaded.")


# --- PDF ---
def pdf_to_images(pdf_bytes: bytes, dpi: int = 144) -> list:
    """Convert PDF bytes thành list PIL Image."""
    images = []
    pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    for i in range(pdf_doc.page_count):
        page = pdf_doc[i]
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        Image.MAX_IMAGE_PIXELS = None
        img_data = pixmap.tobytes("png")
        img = Image.open(io.BytesIO(img_data)).convert("RGB")
        images.append(img)
    pdf_doc.close()
    return images


def pil_to_pdf(pil_images: list) -> bytes:
    """Convert list PIL Image thành PDF bytes."""
    if not pil_images:
        return b""
    buf_list = []
    for img in pil_images:
        if img.mode != "RGB":
            img = img.convert("RGB")
        b = io.BytesIO()
        img.save(b, format="JPEG", quality=95)
        buf_list.append(b.getvalue())
    return img2pdf.convert(buf_list)


# --- Text processing (theo run_dpsk_ocr2_image.py) ---
def _re_match(text: str):
    """Trích ref tags - pattern giống script."""
    pattern = r"(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)"
    matches = re.findall(pattern, text, re.DOTALL)
    matches_image, matches_other = [], []
    for m in matches:
        if "<|ref|>image<|/ref|>" in m[0]:
            matches_image.append(m[0])
        else:
            matches_other.append(m[0])
    return matches, matches_image, matches_other


def _strip_llm_special_tokens(content: str) -> str:
    """Xóa token EOS/pad do vLLM / model trả về (kể cả có khoảng trắng)."""
    patterns = [
        r"<\s*\|\s*redacted_end_of_sentence\s*\|\s*>",
        r"<\s*\|\s*end_of_sentence\s*\|\s*>",
        r"<\s*\|\s*pad\s*\|\s*>",
        r"<\s*\|\s*redacted_pad\s*\|\s*>",
        # Dạng không có khoảng quanh |
        r"<\|redacted_end_of_sentence\|>",
        r"<\|end_of_sentence\|>",
        r"<\|pad\|>",
        r"<\|redacted_pad\|>",
    ]
    for pat in patterns:
        content = re.sub(pat, "", content, flags=re.IGNORECASE)
    return content


def _clean_markdown_like_script(raw: str) -> str:
    """
    Làm sạch markdown giống run_dpsk_ocr2_image.py + token nhiễu từ model.
    """
    content = raw.replace("\x00", "")
    content = _strip_llm_special_tokens(content)
    content = content.strip()
    return content


def _finalize_markdown_for_export(content: str) -> str:
    """
    Chuẩn hóa markdown trước khi trả API: bỏ dấu phân trang, gộp newline.
    """
    # Thay phân trang PDF bằng ngắt đoạn (có thể tắt bằng KEEP_PAGE_SPLIT_IN_MARKDOWN=1)
    if os.environ.get("KEEP_PAGE_SPLIT_IN_MARKDOWN", "").lower() not in ("1", "true", "yes"):
        content = re.sub(
            r"\s*<---\s*Page Split\s*--->\s*",
            "\n\n",
            content,
            flags=re.IGNORECASE,
        )
    content = _strip_llm_special_tokens(content)
    content = content.replace("\n\n\n\n", "\n\n").replace("\n\n\n", "\n\n")
    return content.strip()


def _postprocess_markdown_like_script(
    content: str, matches_image: list, matches_other: list, page_idx: int = 0
) -> str:
    """Postprocess giống run_dpsk_ocr2_image (dòng 241-245)."""
    for idx, m in enumerate(matches_image):
        content = content.replace(m, f"![](images/{page_idx}_{idx}.jpg)\n")
    for m in matches_other:
        content = content.replace(m, "").replace("\\coloneqq", ":=").replace("\\eqqcolon", "=:")
    content = content.replace("\n\n\n\n", "\n\n").replace("\n\n\n", "\n\n")
    return _finalize_markdown_for_export(content)


def _extract_coords(ref_text, w, h):
    try:
        label_type = ref_text[1]
        cor_list = eval(ref_text[2])
        return label_type, cor_list
    except Exception:
        return None


def _draw_boxes(image, refs, prefix=""):
    w, h = image.size
    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)
    overlay = Image.new("RGBA", img_draw.size, (0, 0, 0, 0))
    draw2 = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()
    img_idx = 0
    cropped_images = []

    for ref in refs:
        try:
            r = _extract_coords(ref, w, h)
            if not r:
                continue
            label_type, points_list = r
            color = (
                np.random.randint(0, 200),
                np.random.randint(0, 200),
                np.random.randint(0, 255),
            )
            color_a = color + (20,)
            for pts in points_list:
                x1, y1, x2, y2 = pts
                x1 = int(x1 / 999 * w)
                y1 = int(y1 / 999 * h)
                x2 = int(x2 / 999 * w)
                y2 = int(y2 / 999 * h)
                if label_type == "image":
                    try:
                        cropped = image.crop((x1, y1, x2, y2))
                        cropped_images.append(cropped)
                    except Exception:
                        pass
                    img_idx += 1
                try:
                    wd = 4 if label_type == "title" else 2
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=wd)
                    draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0))
                    tx, ty = x1, max(0, y1 - 15)
                    tb = draw.textbbox((0, 0), label_type, font=font)
                    draw.rectangle([tx, ty, tx + tb[2] - tb[0], ty + tb[3] - tb[1]], fill=(255, 255, 255, 30))
                    draw.text((tx, ty), label_type, font=font, fill=color)
                except Exception:
                    pass
        except Exception:
            continue
    img_draw.paste(overlay, (0, 0), overlay)
    return img_draw, cropped_images


def _clean_formula_batch(text: str) -> str:
    """Giống eval_batch clean_formula: xử lý LaTeX formula."""
    formula_pattern = r"\\\[(.*?)\\\]"

    def process_formula(match):
        formula = match.group(1)
        formula = re.sub(r"\\quad\s*\([^)]*\)", "", formula)
        formula = formula.strip()
        return r"\[" + formula + r"\]"

    return re.sub(formula_pattern, process_formula, text)


def _re_match_batch(text: str) -> tuple:
    """Giống eval_batch re_match: trả về (matches, mathes_other) - tất cả ref để remove."""
    pattern = r"(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)"
    matches = re.findall(pattern, text, re.DOTALL)
    mathes_other = [m[0] for m in matches]
    return matches, mathes_other




def _load_image(img_input) -> Image.Image:
    """img_input: path (str), bytes, hoặc PIL Image."""
    if isinstance(img_input, Image.Image):
        return _correct_image_orientation(img_input).convert("RGB")
    if isinstance(img_input, bytes):
        img = Image.open(io.BytesIO(img_input))
        return _correct_image_orientation(img).convert("RGB")
    img = Image.open(img_input)
    return _correct_image_orientation(img).convert("RGB")


def _correct_image_orientation(image: Image.Image) -> Image.Image:
    """Xoay ảnh theo EXIF orientation (giống eval_batch)."""
    try:
        exif = image._getexif()
        if exif is not None:
            orientation_key = None
            for tag, value in ExifTags.TAGS.items():
                if value == "Orientation":
                    orientation_key = tag
                    break
            if orientation_key is not None:
                orientation = exif.get(orientation_key, 1)
                if orientation == 3:
                    image = image.rotate(180, expand=True)
                elif orientation == 6:
                    image = image.rotate(270, expand=True)
                elif orientation == 8:
                    image = image.rotate(90, expand=True)
    except Exception:
        pass
    return image


def _process_single(image: Image.Image, prompt: str, use_fresh_processor: bool = False):
    """use_fresh_processor=True cho batch để tránh shared state giữa các ảnh."""
    proc = DeepseekOCR2Processor() if use_fresh_processor else _get_processor()
    feat = proc.tokenize_with_images(images=[image], bos=True, eos=True, cropping=CROP_MODE)
    return {"prompt": prompt, "multi_modal_data": {"image": feat}}


def _process_single_image_batch(image: Image.Image, prompt: str):
    """Giống eval_batch: processor mới mỗi ảnh."""
    return {
        "prompt": prompt,
        "multi_modal_data": {
            "image": DeepseekOCR2Processor().tokenize_with_images(
                images=[image], bos=True, eos=True, cropping=CROP_MODE
            )
        },
    }


def _process_single_wrapper(args):
    return _process_single(args[0], args[1], use_fresh_processor=args[2] if len(args) > 2 else False)


# --- API chính ---
def ocr_image(
    image_input,
    prompt: Optional[str] = None,
    return_visualization: bool = True,
    return_cropped: bool = True,
) -> dict:
    """
    OCR 1 ảnh.
    image_input: path, bytes, hoặc PIL Image.
    Returns: {markdown, visualization_base64?, cropped_base64?}
    """
    init_engine()
    prompt = prompt or PROMPT_DEFAULT
    image = _load_image(image_input)
    proc = _get_processor()
    feat = proc.tokenize_with_images(images=[image], bos=True, eos=True, cropping=CROP_MODE)
    req = [{"prompt": prompt, "multi_modal_data": {"image": feat}}]
    out = _llm.generate(req, sampling_params=_sampling_params)[0]
    raw = out.outputs[0].text
    raw = _clean_markdown_like_script(raw)
    matches, matches_image, matches_other = _re_match(raw)
    img_draw, cropped = _draw_boxes(image.copy(), matches, prefix="0")
    markdown = _postprocess_markdown_like_script(raw, matches_image, matches_other, 0)

    result = {"markdown": markdown, "markdown_raw": raw}
    if return_visualization:
        buf = io.BytesIO()
        img_draw.save(buf, format="JPEG", quality=90)
        result["visualization_base64"] = base64.b64encode(buf.getvalue()).decode()
    if return_cropped and cropped:
        result["cropped_base64"] = [
            base64.b64encode(_pil_to_bytes(c)).decode() for c in cropped
        ]
    return result


def ocr_pdf(
    pdf_bytes: bytes,
    prompt: Optional[str] = None,
    return_layout_pdf_base64: bool = False,
    return_page: bool = False,
) -> dict:
    """
    OCR PDF nhiều trang.
    Returns: {markdown, pages[], layout_pdf_base64?, cropped_by_page?}
    """
    init_engine()
    prompt = prompt or PROMPT_DEFAULT
    images = pdf_to_images(pdf_bytes)
    if not images:
        return {"markdown": "", "pages": [], "error": "No pages in PDF"}

    # Tuần tự + processor mới mỗi ảnh: tránh sai kết quả ảnh 2+ trong batch
    inputs = [_process_single(img, prompt, use_fresh_processor=True) for img in images]
    outputs = _llm.generate(inputs, sampling_params=_sampling_params)

    contents = []
    draw_images = []
    all_cropped = []

    for jdx, (out, img) in enumerate(zip(outputs, images)):
        content = _clean_markdown_like_script(out.outputs[0].text)
        matches, matches_image, matches_other = _re_match(content)
        img_draw, cropped = _draw_boxes(img.copy(), matches, prefix=str(jdx))
        draw_images.append(img_draw)
        all_cropped.append([_pil_to_bytes(c) for c in cropped])
        md = _postprocess_markdown_like_script(content, matches_image, matches_other, jdx)
        contents.append(md)

    full_md = "\n<--- Page Split --->\n".join(contents)
    full_md = _finalize_markdown_for_export(full_md)
    result = {"markdown": full_md}
    if return_page:
        result["pages"] = contents
    if return_layout_pdf_base64 and draw_images:
        pdf_b = pil_to_pdf(draw_images)
        result["layout_pdf_base64"] = base64.b64encode(pdf_b).decode()
    result["cropped_by_page"] = [[base64.b64encode(b).decode() for b in page] for page in all_cropped]
    return result


def ocr_batch(
    images: list,
    prompt: Optional[str] = None,
) -> list:
    """
    OCR nhiều ảnh.
    - ThreadPoolExecutor preprocess + DeepseekOCR2Processor() mới mỗi ảnh
    - llm.generate(batch_inputs) - full batch 1 lần
    - clean_formula + remove refs
    """
    init_engine()
    prompt = prompt or PROMPT_DEFAULT
    loaded = [_load_image(im) for im in images]
    # Preprocess 
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        batch_inputs = list(
            executor.map(lambda img: _process_single_image_batch(img, prompt), loaded)
        )
    outputs_list = _llm.generate(batch_inputs, sampling_params=_sampling_params)
    # Postprocess 
    results = []
    for i, out in enumerate(outputs_list):
        content = _clean_markdown_like_script(out.outputs[0].text)
        content = _clean_formula_batch(content)
        _, mathes_other = _re_match_batch(content)
        for m in mathes_other:
            content = content.replace(m, "").replace("\\coloneqq", ":=").replace("\\eqqcolon", "=:")
        content = content.replace("\n\n\n\n", "\n\n").replace("\n\n\n", "\n\n").strip()
        content = _finalize_markdown_for_export(content)
        results.append({"index": i, "markdown": content})
    return results


def _pil_to_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()
