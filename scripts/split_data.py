# scripts/split_data.py

import json
import random
from pathlib import Path

input_path = Path("data/audit_qa_augmented.jsonl")
train_path = Path("data/audit_train.jsonl")
eval_path = Path("data/audit_eval.jsonl")

random.seed(42)

with input_path.open("r", encoding="utf-8") as f:
    data = [json.loads(line) for line in f if line.strip()]

random.shuffle(data)

eval_size = max(20, int(len(data) * 0.1))
eval_data = data[:eval_size]
train_data = data[eval_size:]

with train_path.open("w", encoding="utf-8") as f:
    for item in train_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

with eval_path.open("w", encoding="utf-8") as f:
    for item in eval_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"训练集：{len(train_data)} 条 -> {train_path}")
print(f"测试集：{len(eval_data)} 条 -> {eval_path}")
