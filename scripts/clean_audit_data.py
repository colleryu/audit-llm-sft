# scripts/clean_audit_data.py

import json
import re
from pathlib import Path

input_path = Path("data/audit_qa.jsonl")
output_path = Path("data/audit_qa_clean.jsonl")

def clean_instruction(instr):
    """
    清理 instruction：
    - 去掉问题序号，如 '问题1 ' 
    - 去掉来源，如 '_审计署网站'
    """
    # 去掉开头问题序号
    instr = re.sub(r"^问题\d+\s*", "", instr)
    # 去掉来源信息
    instr = re.sub(r"_.*?$", "", instr)
    return instr.strip()

def clean_output(output):
    """
    清理 output：
    - 去掉网页导航 '首页 > ... > 正文'
    - 去掉 '字号：' 等无关文本
    - 合并多余空格
    """
    # 去掉导航
    output = re.sub(r"首页.*正文", "", output)
    # 去掉字号信息
    output = re.sub(r"字号：", "", output)
    # 多余空格替换为一个空格
    output = re.sub(r"\s+", " ", output)
    return output.strip()

with input_path.open("r", encoding="utf-8") as f_in, \
     output_path.open("w", encoding="utf-8") as f_out:
    count = 0
    for line in f_in:
        item = json.loads(line)
        instruction = clean_instruction(item.get("instruction", ""))
        output = clean_output(item.get("output", ""))
        if not instruction or not output:
            continue  # 跳过空条目
        json_line = {
            "instruction": instruction,
            "input": "",  # 保留空 input
            "output": output
        }
        f_out.write(json.dumps(json_line, ensure_ascii=False) + "\n")
        count += 1

print(f"✅ 清洗完成，生成 {output_path}，共 {count} 条有效问答")
