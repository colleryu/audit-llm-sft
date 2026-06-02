from huggingface_hub import upload_folder
from pathlib import Path

# LoRA 模型路径
model_dir = Path("outputs/deepseek_r1_lora")

# 你的 Hugging Face 用户名 + 仓库名
repo_id = "colleryu/deepseek-r1-1.5b-audit-lora"

# 上传整个文件夹到 HF Hub
upload_folder(
    folder_path=str(model_dir),
    repo_id=repo_id,
    path_in_repo="",      # 上传到仓库根目录
    repo_type="model",
    ignore_patterns=["*.pyc", "*.ipynb_checkpoints"]
)

print(f"✅ 上传完成: https://huggingface.co/{repo_id}")
