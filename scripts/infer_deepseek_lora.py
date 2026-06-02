import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


base_model = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
lora_path = "outputs/deepseek_r1_lora"


tokenizer = AutoTokenizer.from_pretrained(
    base_model,
    trust_remote_code=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token



if tokenizer.eos_token is None:
    # 设置一个默认 EOS
    tokenizer.eos_token = "<|endoftext|>"  
    tokenizer.add_special_tokens({"eos_token": tokenizer.eos_token})

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

model = PeftModel.from_pretrained(model, lora_path)
model.eval()


def ask(question):
    prompt = (
        "<|im_start|>system\n"
        "你是一个审计领域助手。请用准确、简洁、专业的语言回答审计相关问题，不要重复，不要编造。请用简洁、准确、专业的语言回答，不要重复，不要加入额外内容。\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{question}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            repetition_penalty=1.25,
            no_repeat_ngram_size=6,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,

        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    )

    return response.strip()


if __name__ == "__main__":
    while True:
        question = input("\n请输入审计问题，输入 q 退出：\n> ").strip()

        if question.lower() in ["q", "quit", "exit"]:
            break

        answer = ask(question)
        print("\n模型回答：")
        print(answer)
