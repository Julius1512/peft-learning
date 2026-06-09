"""
Phase 1: 情感分类推理测试
加载训练好的 LoRA adapter，对新文本进行情感分类
"""
import torch
from peft import PeftModel, PeftConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ═══════════════════════════════════════════════════
# 1. 加载模型（基础模型 + LoRA adapter）
# ═══════════════════════════════════════════════════

ADAPTER_PATH = "./output/sentiment-lora/final"
BASE_MODEL = "distilbert-base-uncased"

print("加载基础模型...")
base_model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=2,
    device_map="auto",
)

print(f"加载 LoRA adapter: {ADAPTER_PATH}")
# 查看 adapter 配置
adapter_config = PeftConfig.from_pretrained(ADAPTER_PATH)
print(f"  r={adapter_config.r}, alpha={adapter_config.lora_alpha}")
print(f"  target_modules={adapter_config.target_modules}")

model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)

# ═══════════════════════════════════════════════════
# 2. 测试样本
# ═══════════════════════════════════════════════════

test_samples = [
    # 明显的正面
    "This movie was absolutely fantastic! I loved every minute of it. The acting was superb and the plot kept me on the edge of my seat.",
    "One of the best films I have ever seen. Brilliant cinematography and a heartwarming story that will stay with me forever.",
    # 明显的负面
    "What a complete waste of time and money. The acting was terrible and the plot made no sense whatsoever.",
    "I can't believe I sat through this garbage. Worst movie of the year, hands down. Avoid at all costs.",
    # 中性/模糊
    "It was okay I guess. Nothing special, but not terrible either. Some parts were good, others were boring.",
    "The movie started strong but the ending fell flat. Decent performances but the script needed work.",
    # 反讽（对模型是个挑战）
    "Oh great, another masterpiece of modern cinema... said no one ever. This film is a masterclass in how not to make movies.",
]

print("\n" + "=" * 60)
print("推理结果")
print("=" * 60)

for i, text in enumerate(test_samples, 1):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )
    # 确保在相同设备上
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    probs = torch.softmax(logits, dim=-1)[0]
    pred = logits.argmax(dim=-1).item()

    label = "👍 正面" if pred == 1 else "👎 负面"
    neg_conf = probs[0].item() * 100
    pos_conf = probs[1].item() * 100

    print(f"\n[{i}] {label}")
    print(f"    负面: {neg_conf:.1f}% | 正面: {pos_conf:.1f}%")
    print(f"    文本: {text[:100]}...")

# ═══════════════════════════════════════════════════
# 3. 交互式测试（可选）
# ═══════════════════════════════════════════════════

print("\n" + "=" * 60)
print("交互式测试模式（输入 'q' 退出）")
print("=" * 60)

while True:
    try:
        text = input("\n输入英文评论 > ").strip()
        if text.lower() in ["q", "quit", "exit"]:
            break
        if not text:
            continue

        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        probs = torch.softmax(outputs.logits, dim=-1)[0]
        pred = outputs.logits.argmax(dim=-1).item()
        label = "👍 正面" if pred == 1 else "👎 负面"
        print(f"  {label} (正面 {probs[1].item()*100:.1f}%)")

    except KeyboardInterrupt:
        break

print("再见！")
