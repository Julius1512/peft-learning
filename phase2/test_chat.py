"""
Phase 2: QLoRA 对话推理测试
加载训练好的 QLoRA adapter，进行交互式对话
"""
import torch
from peft import PeftModel, PeftConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextStreamer,
)

# ═══════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════

ADAPTER_PATH = "./output/qwen-chat-qlora/final"
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# 生成参数
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.05

# ═══════════════════════════════════════════════════
# 1. 加载模型
# ═══════════════════════════════════════════════════

print("加载 QLoRA 模型...")

# 用 4-bit 加载（省显存，推理也用得上）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

print(f"  基础模型: {BASE_MODEL}")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

# 查看 adapter 配置
print(f"  Adapter: {ADAPTER_PATH}")
adapter_config = PeftConfig.from_pretrained(ADAPTER_PATH)
print(f"  LoRA: r={adapter_config.r}, alpha={adapter_config.lora_alpha}")

# 合并 adapter
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"  模型就绪！显存占用: {torch.cuda.memory_allocated() / 1e9:.2f} GB\n")

# ═══════════════════════════════════════════════════
# 2. 对话函数
# ═══════════════════════════════════════════════════


def chat(message, history=None, stream=True):
    """
    单轮对话
    history: [(user_msg, assistant_msg), ...]
    """
    # 构建 Qwen ChatML 格式消息
    messages = [{"role": "system", "content": "你是一个有用且友好的AI助手。"}]

    if history:
        for user_msg, assistant_msg in history:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": assistant_msg})

    messages.append({"role": "user", "content": message})

    # 使用 Qwen 的 chat template
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    # 生成
    with torch.no_grad():
        if stream:
            # 流式输出
            streamer = TextStreamer(
                tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
            )
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                do_sample=True,
                streamer=streamer,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        else:
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

    # 解码（只取新生成的部分）
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return response.strip()


# ═══════════════════════════════════════════════════
# 3. 预设测试
# ═══════════════════════════════════════════════════

print("=" * 60)
print("预设测试问题")
print("=" * 60)

test_questions = [
    "你好！请简单介绍一下自己",
    "请用一句话解释什么是机器学习",
    "写一首关于秋天的五言绝句",
]

for q in test_questions:
    print(f"\n[问] {q}")
    print(f"[答] ", end="", flush=True)
    answer = chat(q)
    if not answer:  # 如果流式输出已经打印了
        print()     # 只换行
    print("-" * 40)

# ═══════════════════════════════════════════════════
# 4. 交互式对话
# ═══════════════════════════════════════════════════

print("\n" + "=" * 60)
print("交互式对话模式")
print("  - 输入问题开始对话")
print("  - 输入 'clear' 清除对话历史")
print("  - 输入 'q' 退出")
print("  - 输入 'no-stream' 切换流式/非流式输出")
print("=" * 60)

use_stream = True
history = []

while True:
    try:
        user_input = input("\n🧑 > ").strip()

        if not user_input:
            continue

        if user_input.lower() in ["q", "quit", "exit"]:
            print("再见！")
            break

        if user_input.lower() == "clear":
            history = []
            print("对话历史已清除")
            continue

        if user_input.lower() == "no-stream":
            use_stream = not use_stream
            print(f"流式输出: {'开启' if use_stream else '关闭'}")
            continue

        # 生成回复
        print("🤖 > ", end="", flush=True)
        response = chat(user_input, history=history, stream=use_stream)
        if use_stream:
            # 流式输出已经打印了内容，只需换行
            pass
        else:
            print(response)

        # 保存历史
        # 如果是流式输出，需要从 streamer 获取完整响应
        # 这里简化处理：非流式时保存历史
        if not use_stream:
            history.append((user_input, response))

    except KeyboardInterrupt:
        print("\n再见！")
        break
