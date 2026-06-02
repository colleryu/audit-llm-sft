from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig


# ==== 文件路径 ====
data_path = Path("data/audit_train.jsonl")
output_dir = Path("outputs/deepseek_r1_lora")

# ==== 模型名称 ====
model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"


# ==== 数据集加载 ====
dataset = load_dataset(
    "json",
    data_files={"train": str(data_path)},
    split="train"
)


def format_example(example):
    """
    构建训练文本：system prompt + 用户问题 + 审计答案
    """
    instruction = example["instruction"].strip()
    output = example["output"].strip()

    text = (
        "<|im_start|>system\n"
        "你是一个审计领域助手，擅长回答审计法规、审计流程、审计整改和审计实务相关问题。"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{instruction}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"{output}"
        "<|im_end|>"
    )

    return {"text": text}


dataset = dataset.map(format_example)


# ==== tokenizer ====
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True
)

# 防止部分模型没有 pad_token 导致训练报错
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# ==== 模型加载 ====
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

model.config.use_cache = False


# ==== LoRA 配置 ====
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ]
)


# ==== 训练配置 ====
training_args = SFTConfig(
    output_dir=str(output_dir),

    # 数据字段和长度限制放这里
    dataset_text_field="text",
    max_length=1024,

    # 训练参数
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    num_train_epochs=3,

    # 日志和保存
    logging_steps=10,
    save_steps=200,
    save_total_limit=2,

    # 显存相关
    fp16=True,
    report_to="none"
)


# ==== Trainer ====
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config
)


# ==== 开始训练 ====
trainer.train()

# ==== 保存 LoRA 适配器 ====
trainer.save_model(str(output_dir))

print(f"✅ 微调完成，LoRA 模型保存在：{output_dir}")
