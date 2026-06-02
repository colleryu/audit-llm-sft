from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

base_model = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
lora_path = "outputs/deepseek_r1_lora"

tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, lora_path)
model.eval()

question = "国家审计可以分为哪几类？"
prompt = (
    "<|im_start|>system\n"
    "你是一个审计领域助手，擅长回答审计法规、审计流程、审计整改和审计实务相关问题。\n"
    "<|im_end|>\n"
    "<|im_start|>user\n"
    f"{question}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7, top_p=0.9, do_sample=True)

response = tokenizer.decode(outputs[0], skip_special_tokens=False)
print(response)
