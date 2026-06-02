# Audit-LLM-SFT

本项目基于 DeepSeek-R1 1.5B 模型做 LoRA 微调，训练数据为审计问答数据，微调后模型能回答审计专业问题。

## 文件结构

- `data/` - 清洗和增强后的问答数据
- `scripts/` - 数据处理、微调训练、推理脚本
- `outputs/` - LoRA 微调权重（注意：不要上传原始大模型）
- `.venv/` - Python 虚拟环境（已忽略）

## 使用方法

1. 安装依赖：
```bash
uv add torch transformers datasets accelerate peft trl bitsandbytes sentencepiece

2.微调：
uv run python scripts/train_deepseek_lora.py

3.推理：
uv run python scripts/infer_deepseek_lora.py

4.LoRA 权重可直接加载：
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
lora_model = "outputs/deepseek_r1_lora"

tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base_model, trust_remote_code=True)
model = PeftModel.from_pretrained(model, lora_model)
