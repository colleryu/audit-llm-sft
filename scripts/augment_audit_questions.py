import json
import re
from pathlib import Path
import random

input_path = Path("data/audit_qa_final.jsonl")
output_path = Path("data/audit_qa_augmented.jsonl")

# 预定义同义模板（每条问题随机选择一个模板生成变体）
synonym_templates = [
    "请说明 {}",
    "关于 {}，能详细介绍一下吗？",
    "如何理解 {}",
    "{} 有哪些具体内容？",
    "你能解释一下 {} 吗？",
    "针对 {} 的规定是什么？"
]

def generate_variants(question, n_variants=1):
    """
    给原问题生成 n 个同义问题
    """
    variants = []
    for _ in range(n_variants):
        template = random.choice(synonym_templates)
        new_question = template.format(question)
        variants.append(new_question)
    return variants

count = 0
with input_path.open("r", encoding="utf-8") as f_in, \
     output_path.open("w", encoding="utf-8") as f_out:

    for line in f_in:
        item = json.loads(line)
        instruction = item.get("instruction", "").strip()
        output = item.get("output", "").strip()

        if not instruction or not output:
            continue

        # 写入原始问答
        f_out.write(json.dumps({
            "instruction": instruction,
            "input": "",
            "output": output
        }, ensure_ascii=False) + "\n")
        count += 1

        # 生成 1~2 个同义问题变体
        variants = generate_variants(instruction, n_variants=2)
        for var_q in variants:
            f_out.write(json.dumps({
                "instruction": var_q,
                "input": "",
                "output": output
            }, ensure_ascii=False) + "\n")
            count += 1

print(f"✅ 数据增强完成，生成 {output_path}，共 {count} 条问答（含变体）")
