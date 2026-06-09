"""
Phase 2: 中文对话 QLoRA 指令微调
用 4-bit QLoRA (量化 LoRA) 微调 Qwen2.5-7B-Instruct

目标: 让模型学会遵循自定义指令格式
显存: 4090 24GB 上约 12-16GB，训练约 4-8 小时
"""
import os
import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# ═══════════════════════════════════════════════════
# 0. 配置
# ═══════════════════════════════════════════════════

# 模型选择（4090 24GB）
#   Qwen/Qwen2.5-7B-Instruct   → ~14GB，首选
#   Qwen/Qwen2.5-14B-Instruct  → ~22GB，挑战更大模型
#   Qwen/Qwen2.5-3B-Instruct   → ~7GB，快速实验
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
OUTPUT_DIR = "./output/qwen-chat-qlora"
DATA_PATH = "./phase2/training_data.json"  # 你的训练数据

# QLoRA 量化配置
LOAD_IN_4BIT = True
BNB_4BIT_QUANT_TYPE = "nf4"         # NormalFloat4
BNB_4BIT_COMPUTE_DTYPE = "float16"  # 计算时用 FP16
BNB_4BIT_USE_DOUBLE_QUANT = True    # 双重量化，再省 ~0.5GB

# LoRA 配置
LORA_R = 16
LORA_ALPHA = 32           # 缩放 = alpha/r = 2
LORA_DROPOUT = 0.05
# Qwen2.5 的线性层名称
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",       # 自注意力
    "gate_proj", "up_proj", "down_proj",            # FFN (SwiGLU)
]

# 训练配置（4090 24GB 舒适配置）
PER_DEVICE_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 2   # 等效 batch = 4*2 = 8
MAX_SEQ_LENGTH = 2048             # 最大序列长度
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3
WARMUP_RATIO = 0.03

# ═══════════════════════════════════════════════════
# 1. QLoRA 4-bit 量化配置
# ═══════════════════════════════════════════════════

print("=" * 60)
print("Phase 2: QLoRA 中文对话微调")
print("=" * 60)

print(f"\n模型: {MODEL_NAME}")
print(f"LoRA: r={LORA_R}, alpha={LORA_ALPHA}")
print(f"量化: {BNB_4BIT_QUANT_TYPE} 4-bit, 双重量化={'是' if BNB_4BIT_USE_DOUBLE_QUANT else '否'}")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=LOAD_IN_4BIT,
    bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
    bnb_4bit_compute_dtype=getattr(torch, BNB_4BIT_COMPUTE_DTYPE),
    bnb_4bit_use_double_quant=BNB_4BIT_USE_DOUBLE_QUANT,
)

# ═══════════════════════════════════════════════════
# 2. 加载量化模型
# ═══════════════════════════════════════════════════

print(f"\n加载量化模型...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

# Gradient checkpointing — 用计算换显存
model.gradient_checkpointing_enable()
# 准备模型用于 k-bit 训练
model = prepare_model_for_kbit_training(model)

# ═══════════════════════════════════════════════════
# 3. Tokenizer
# ═══════════════════════════════════════════════════

print(f"加载 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

# Qwen 的 tokenizer 设置
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"  # 训练时用 right padding

# ═══════════════════════════════════════════════════
# 4. LoRA 配置
# ═══════════════════════════════════════════════════

print(f"\n配置 LoRA (r={LORA_R}, alpha={LORA_ALPHA})...")
print(f"目标模块: {TARGET_MODULES}")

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

# ═══════════════════════════════════════════════════
# 5. 数据准备
# ═══════════════════════════════════════════════════

# Qwen2.5 的 Chat Template
QWEN_CHAT_TEMPLATE = """<|im_start|>system
你是一个有用且友好的AI助手。<|im_end|>
<|im_start|>user
{instruction}{input_text}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>"""


def format_instruction_qwen(example):
    """将 Alpaca 格式数据转为 Qwen ChatML 格式"""
    instruction = example.get("instruction", "")
    input_text = example.get("input", "")
    output = example.get("output", "")

    if input_text:
        input_text = "\n" + input_text

    formatted = QWEN_CHAT_TEMPLATE.format(
        instruction=instruction,
        input_text=input_text,
        output=output,
    )
    return {"text": formatted}


print(f"\n加载训练数据...")

# 尝试多种数据源
if os.path.exists(DATA_PATH):
    # 本地 JSON 文件
    print(f"  从本地文件加载: {DATA_PATH}")
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")
else:
    # 使用在线中文 Alpaca 数据集
    print("  本地数据未找到，使用在线数据: silk-road/alpaca-data-gpt4-chinese")
    dataset = load_dataset("silk-road/alpaca-data-gpt4-chinese", split="train")

print(f"  数据集大小: {len(dataset)} 条")

# 格式化数据
dataset = dataset.map(format_instruction_qwen, remove_columns=dataset.column_names)
print(f"  格式化后样本预览:\n{dataset[0]['text'][:300]}...\n")

# 分割训练/验证
dataset = dataset.train_test_split(test_size=0.05, seed=42)
train_dataset = dataset["train"]
eval_dataset = dataset["test"]
print(f"  训练集: {len(train_dataset)} 条")
print(f"  验证集: {len(eval_dataset)} 条")

# ═══════════════════════════════════════════════════
# 6. 训练参数
# ═══════════════════════════════════════════════════

print(f"\n配置训练参数...")
print(f"  batch_size={PER_DEVICE_BATCH_SIZE}, grad_accum={GRADIENT_ACCUMULATION_STEPS}")
print(f"  等效 batch={(PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)}")
print(f"  max_seq_length={MAX_SEQ_LENGTH}")
print(f"  lr={LEARNING_RATE}, epochs={NUM_EPOCHS}")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
    per_device_eval_batch_size=PER_DEVICE_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    # 学习率调度
    learning_rate=LEARNING_RATE,
    warmup_ratio=WARMUP_RATIO,
    lr_scheduler_type="cosine",
    # 日志和保存
    logging_steps=10,
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    report_to="tensorboard",
    save_strategy="steps",
    save_steps=500,
    save_total_limit=2,
    evaluation_strategy="steps",
    eval_steps=500,
    load_best_model_at_end=True,
    # 精度和优化
    fp16=True,
    optim="paged_adamw_8bit",     # QLoRA 推荐：分页 8-bit AdamW
    max_grad_norm=0.3,
    # 其他
    remove_unused_columns=False,
    gradient_checkpointing=True,
    dataloader_num_workers=0,     # 用 0 避免多进程问题
    ddp_find_unused_parameters=False,
)

# ═══════════════════════════════════════════════════
# 7. SFTTrainer（TRL 提供的指令微调专用 Trainer）
# ═══════════════════════════════════════════════════

print(f"\n初始化 SFTTrainer...")
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    dataset_text_field="text",      # 使用我们格式化的 "text" 字段
    max_seq_length=MAX_SEQ_LENGTH,
    packing=False,                  # False 更安全，True 省显存但可能截断对话
)

# ═══════════════════════════════════════════════════
# 8. 训练
# ═══════════════════════════════════════════════════

print(f"\n{'=' * 60}")
print(f"开始训练！")
print(f"预计时间: {NUM_EPOCHS * len(train_dataset) / (PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS):.0f} steps")
print(f"{'=' * 60}\n")

trainer.train()

# ═══════════════════════════════════════════════════
# 9. 保存
# ═══════════════════════════════════════════════════

final_path = os.path.join(OUTPUT_DIR, "final")
print(f"\n保存模型到: {final_path}")

trainer.save_model(final_path)
tokenizer.save_pretrained(final_path)

# 查看保存的文件
total_size = 0
for f in sorted(os.listdir(final_path)):
    fpath = os.path.join(final_path, f)
    if os.path.isfile(fpath):
        size_mb = os.path.getsize(fpath) / 1024 / 1024
        total_size += size_mb
        print(f"  {f}: {size_mb:.2f} MB")

print(f"\n  总 adapter 大小: {total_size:.2f} MB")
print(f"  （对比: 完整 Qwen2.5-7B 约 14GB，节省 {14*1024/total_size:.0f}x）")

# 打印显存峰值
if torch.cuda.is_available():
    print(f"\n  显存峰值: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

print(f"\n✅ Phase 2 完成！")
print(f"   训练好的 QLoRA adapter: {final_path}")
print(f"   用以下命令测试:")
print(f"   python phase2/test_chat.py")
