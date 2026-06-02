# scripts/prepare_audit_data.py

import json
import re
from pathlib import Path

input_path = Path("data/audit_knowledge.json")
output_path = Path("data/audit_qa.jsonl")

def clean_content(text):
    """
    清理正文中的多余字符、标签和空白
    """
    # 去掉 HTML 样式符号和多余空格
    text = re.sub(r"[\n\r]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    # 去掉特殊字符 [大][中][小][关闭][打印] 等
    text = re.sub(r"【.*?】", "", text)
    return text.strip()

# 读取 JSON
with input_path.open("r", encoding="utf-8") as f:
    data = json.load(f)

with output_path.open("w", encoding="utf-8") as f_out:
    for item in data:
        # 尝试从标题或正文提取问题
        title = item.get("title", "").strip()
        content = item.get("content", "")
        content = clean_content(content)

        # 从 content 中提取问题句（可选）
        # 这里假设每条 content 都是从网页抓下来的问题+答案，问题可能在 content 开头
        # 如果 content 中包含 “问题” 字样，尝试分离
        match = re.match(r"问题\d+\s*(.*?)\s*([^\n]+)", content)
        if match:
            instruction = match.group(1).strip()
            output = content[match.end():].strip()
        else:
            # 否则直接用 title 作为问题
            instruction = title
            output = content

        # 构建 JSONL
        json_line = {
            "instruction": instruction,
            "input": "",
            "output": output
        }
        f_out.write(json.dumps(json_line, ensure_ascii=False) + "\n")

print(f"✅ 清洗完成，已生成 {output_path}，共 {len(data)} 条")
