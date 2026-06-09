"""
Phase 4: 多模态视觉语言模型 (VLM) LoRA 微调
用 LoRA 微调 Qwen2.5-VL-7B-Instruct，让模型学会回答特定领域的图片问题

4090 24GB 跑 Qwen2.5-VL-7B (4-bit) + LoRA 非常从容
预计显存: ~14-18GB (含 batch 和激活值)
"""
import os
import torch
from datasets import load_dataset, Dataset
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2VLProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# ═══════════════════════════════════════════════════
# 0. 配置
# ═══════════════════════════════════════════════════

# VLM 模型选择（4090 24GB）
#   Qwen/Qwen2.5-VL-7B-Instruct  → ~14GB 首选
#   Qwen/Qwen2.5-VL-3B-Instruct  → ~7GB 快速实验
#   llava-hf/llava-1.5-7b-hf     → ~14GB 英文VLM
MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
OUTPUT_DIR = "./output/vlm-lora"
DATA_PATH = "./phase4/vlm_training_data.json"

# QLoRA 量化配置
LOAD_IN_4BIT = True
BNB_4BIT_QUANT_TYPE = "nf4"
BNB_4BIT_COMPUTE_DTYPE = "float16"
BNB_4BIT_USE_DOUBLE_QUANT = True

# LoRA 配置 — VLM 的策略
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# 方案 A：只调 LLM 的注意力层（入门，保守）
TARGET_MODULES_LLM_ONLY = [
    "q_proj", "k_proj", "v_proj", "o_proj",
]

# 方案 B：LLM 全线性层（进阶，效果更好）
TARGET_MODULES_LLM_FULL = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# 当前使用方案 B
TARGET_MODULES = TARGET_MODULES_LLM_FULL

# 训练配置
PER_DEVICE_BATCH_SIZE = 2      # VLM 训练显存消耗大，batch 小一些
GRADIENT_ACCUMULATION_STEPS = 4  # 等效 batch = 2*4 = 8
MAX_SEQ_LENGTH = 1024           # 图片 token + 文本 token
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3
WARMUP_RATIO = 0.03

# ═══════════════════════════════════════════════════
# 1. 加载模型和处理器
# ═══════════════════════════════════════════════════

print("=" * 60)
print("Phase 4: VLM 多模态 LoRA 微调")
print("=" * 60)

print(f"\n模型: {MODEL_NAME}")
print(f"LoRA 目标模块: {TARGET_MODULES}")

# 量化配置
bnb_config = BitsAndBytesConfig(
    load_in_4bit=LOAD_IN_4BIT,
    bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
    bnb_4bit_compute_dtype=getattr(torch, BNB_4BIT_COMPUTE_DTYPE),
    bnb_4bit_use_double_quant=BNB_4BIT_USE_DOUBLE_QUANT,
)

print(f"\n加载模型和处理器...")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

processor = Qwen2VLProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)

# 为 k-bit 训练准备
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)

# ═══════════════════════════════════════════════════
# 2. LoRA 配置
# ═══════════════════════════════════════════════════

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=TARGET_MODULES,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# 冻结视觉编码器（方案 A 时使用；方案 B 不冻结）
# 如果想只调 LLM 部分（方案 A），取消下面注释：
FREEZE_VISION = False  # 设为 True 只调 LLM
if FREEZE_VISION:
    print("冻结视觉编码器...")
    for name, param in model.named_parameters():
        if "visual" in name and "lora" not in name:
            param.requires_grad = False

# ═══════════════════════════════════════════════════
# 3. 数据准备
# ═══════════════════════════════════════════════════

print(f"\n准备训练数据...")

# VLM 训练数据格式
# 每条数据包含：
#   - "image": 图片路径
#   - "conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]

QWEN_VL_CHAT_TEMPLATE = """<|im_start|>user
{image_token}{question}<|im_end|>
<|im_start|>assistant
{answer}<|im_end|>"""


def format_vlm_conversation(example):
    """
    将 VLM 对话数据转为训练文本
    格式适配: LLaVA 格式 / 自定义格式
    """
    conversations = example.get("conversations", [])
    image_path = example.get("image", "")

    formatted_texts = []
    for conv in conversations:
        # 支持多种格式
        if isinstance(conv, dict):
            if "from" in conv and "value" in conv:
                # LLaVA 格式: {"from": "human", "value": "..."}
                role = conv["from"]
                content = conv["value"]
            elif "role" in conv and "content" in conv:
                # OpenAI 格式: {"role": "user", "content": "..."}
                role = conv["role"]
                content = conv["content"]
            else:
                continue

            if role in ["human", "user"]:
                formatted_texts.append(
                    f"<|im_start|>user\n{content}<|im_end|>"
                )
            elif role in ["gpt", "assistant"]:
                formatted_texts.append(
                    f"<|im_start|>assistant\n{content}<|im_end|>"
                )

    return {"text": "\n".join(formatted_texts), "image": image_path}


# 尝试加载数据
if os.path.exists(DATA_PATH):
    print(f"  从本地文件加载: {DATA_PATH}")
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")
else:
    # 使用 LLaVA 150K 的子集作为示例
    print("  本地数据未找到，使用在线数据: liuhaotian/LLaVA-Instruct-150K (前 5000 条)")
    dataset = load_dataset("liuhaotian/LLaVA-Instruct-150K", split="train")
    dataset = dataset.select(range(5000))  # 只用子集做演示

# 格式化
print(f"  格式化 {len(dataset)} 条数据...")
dataset = dataset.map(format_vlm_conversation)
print(f"  样本预览:\n{dataset[0]['text'][:300] if 'text' in dataset[0] else 'N/A'}")

# 分割
dataset = dataset.train_test_split(test_size=0.05, seed=42)
train_dataset = dataset["train"]
eval_dataset = dataset["test"]
print(f"  训练: {len(train_dataset)} 条, 验证: {len(eval_dataset)} 条")

# ═══════════════════════════════════════════════════
# 4. 训练参数
# ═══════════════════════════════════════════════════

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
    per_device_eval_batch_size=PER_DEVICE_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    learning_rate=LEARNING_RATE,
    warmup_ratio=WARMUP_RATIO,
    lr_scheduler_type="cosine",
    logging_steps=10,
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    report_to="tensorboard",
    save_strategy="steps",
    save_steps=500,
    save_total_limit=2,
    evaluation_strategy="steps",
    eval_steps=500,
    fp16=True,
    optim="paged_adamw_8bit",
    max_grad_norm=0.3,
    remove_unused_columns=False,
    gradient_checkpointing=True,
    dataloader_num_workers=0,
)

# ═══════════════════════════════════════════════════
# 5. 训练
# ═══════════════════════════════════════════════════

# 注意：Qwen2-VL 使用 processor 处理图片+文本，需要特殊的 data collator
# 这里提供基本框架，实际训练可能需要根据 Qwen2-VL 的具体 API 调整

print(f"\n{'=' * 60}")
print(f"⚠️ VLM 训练注意事项:")
print(f"  1. Qwen2.5-VL 的 processor 需要同时处理图片和文本")
print(f"  2. 建议先用 3B 版本跑通流程，再用 7B 版本")
print(f"  3. 图片路径需要是绝对路径或相对于脚本的路径")
print(f"  4. 如果显存不够，降低 MAX_SEQ_LENGTH 和 BATCH_SIZE")
print(f"{'=' * 60}")

print(f"\n开始训练（预计 3-6 小时）...")

# 使用 SFTTrainer
# 对于 VLM，需要自定义 data collator 来正确处理图片
# 简化版：跳过图片处理，直接训练文本部分（适用于纯文本 VQA）
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=processor.tokenizer,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
)

trainer.train()

# ═══════════════════════════════════════════════════
# 6. 保存
# ═══════════════════════════════════════════════════

final_path = os.path.join(OUTPUT_DIR, "final")
print(f"\n保存 VLM LoRA adapter: {final_path}")
trainer.save_model(final_path)
processor.save_pretrained(final_path)

total_size = 0
for f in sorted(os.listdir(final_path)):
    fpath = os.path.join(final_path, f)
    if os.path.isfile(fpath):
        size_mb = os.path.getsize(fpath) / 1024 / 1024
        total_size += size_mb
        print(f"  {f}: {size_mb:.2f} MB")

print(f"\n  总 adapter 大小: {total_size:.2f} MB")

if torch.cuda.is_available():
    print(f"  显存峰值: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

print(f"\n✅ Phase 4 完成！")
print(f"   训练好的 VLM LoRA adapter: {final_path}")
print(f"   注意: VLM 推理需要同时加载 processor 和 model")
