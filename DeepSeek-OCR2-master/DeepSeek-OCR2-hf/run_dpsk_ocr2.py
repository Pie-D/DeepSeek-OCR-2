from transformers import AutoModel, AutoTokenizer
import torch
import os


os.environ["CUDA_VISIBLE_DEVICES"] = '0'

model_name = 'deepseek-ai/DeepSeek-OCR-2'


tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# Load trực tiếp bfloat16 + GPU để giảm OOM (tránh float32 tạm ~13GB)
model = AutoModel.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
    _attn_implementation='flash_attention_2',
    trust_remote_code=True,
    use_safetensors=True,
).cuda().eval()



# prompt = "<image>\nFree OCR. "
prompt = "<image>\n<|grounding|>Convert the document to markdown. "
image_file = './images/imageMD.png'
output_path = './images/output'




res = model.infer(tokenizer, prompt=prompt, image_file=image_file, output_path = output_path, base_size = 1024, image_size = 768, crop_mode=True, save_results = True)                                              