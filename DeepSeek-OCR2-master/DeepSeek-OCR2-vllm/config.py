import os

BASE_SIZE = 1024
IMAGE_SIZE = 768
CROP_MODE = True
MIN_CROPS= 2
MAX_CROPS= 6 # max:6
MAX_CONCURRENCY = int(os.environ.get('MAX_CONCURRENCY', '100'))
NUM_WORKERS = int(os.environ.get('NUM_WORKERS', '64'))
PRINT_NUM_VIS_TOKENS = False
SKIP_REPEAT = os.environ.get('SKIP_REPEAT', 'true').lower() in ('1', 'true', 'yes')
MODEL_PATH = os.environ.get('MODEL_PATH', 'deepseek-ai/DeepSeek-OCR-2')

# Cho phép override qua biến môi trường (Docker)
# .pdf: run_dpsk_ocr_pdf.py; .jpg/.png: run_dpsk_ocr_image.py; thư mục ảnh: run_dpsk_ocr_eval_batch.py
INPUT_PATH = os.environ.get('INPUT_PATH', '/your/image/path/')
OUTPUT_PATH = os.environ.get('OUTPUT_PATH', '/your/output/path/')

PROMPT = os.environ.get('PROMPT', '<image>\n<|grounding|>Convert the document to markdown.')
# PROMPT = '<image>\nFree OCR.'  # Chỉ extract text, không layout


from transformers import AutoTokenizer

TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
