"""
Phase 1: 情感分类 LoRA 微调
用 LoRA 微调 DistilBERT 做 IMDB 电影评论情感二分类

这是 PEFT 的 "Hello World" —— 完整走通 LoRA 全流程
训练时间: 4090 上约 5-10 分钟 (2K 样本)
LoRA adapter 大小: < 5MB
"""
import os
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, f1_score

# ═══════════════════════════════════════════════════
# 0. 配置（你主要修改这里）
# ═══════════════════════════════════════════════════

MODEL_NAME = "distilbert-base-uncased"   # 67M 参数，极小
OUTPUT_DIR = "./output/sentiment-lora"
NUM_TRAIN_SAMPLES = 2000                 # 训练样本数（调小加速实验）
NUM_EVAL_SAMPLES = 500                   # 验证样本数
MAX_LENGTH = 256                         # 最大序列长度

# LoRA 配置
LORA_R = 8
LORA_ALPHA = 16          # 缩放因子 = alpha/r = 2
LORA_DROPOUT = 0.1
TARGET_MODULES = ["q_lin", "v_lin"]  # DistilBERT 注意力层的 query 和 value

# 训练配置
BATCH_SIZE = 16           # 4090 可以用 32-64，这里保守点
LEARNING_RATE = 2e-4      # LoRA 用比全量微调高一些的 lr
NUM_EPOCHS = 3

# ═══════════════════════════════════════════════════
# 1. 加载数据
# ═══════════════════════════════════════════════════

print("加载 IMDB 数据集...")
dataset = load_dataset("imdb")

# 用小数据集加速实验
train_data = dataset["train"].shuffle(seed=42).select(range(NUM_TRAIN_SAMPLES))
eval_data = dataset["test"].shuffle(seed=42).select(range(NUM_EVAL_SAMPLES))

print(f"  训练集: {len(train_data)} 条")
print(f"  验证集: {len(eval_data)} 条")

# 查看一条样本
print(f"\n  样本预览: {train_data[0]['text'][:100]}...")
print(f"  标签: {'正面' if train_data[0]['label'] == 1 else '负面'}")

# ═══════════════════════════════════════════════════
# 2. Tokenizer
# ═══════════════════════════════════════════════════

print(f"\n加载 Tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# DistilBERT 没有 pad_token，用 eos_token 代替
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def tokenize_fn(examples):
    """将文本转为 input_ids + attention_mask"""
    return tokenizer(
        examples["text"],
        truncation=True,
        padding=False,  # 用 DataCollatorWithPadding 动态 padding
        max_length=MAX_LENGTH,
    )


train_data = train_data.map(tokenize_fn, batched=True)
eval_data = eval_data.map(tokenize_fn, batched=True)

# 设置模型需要的列
train_data = train_data.rename_column("label", "labels")
eval_data = eval_data.rename_column("label", "labels")
train_data.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
eval_data.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# ═══════════════════════════════════════════════════
# 3. 加载基础模型
# ═══════════════════════════════════════════════════

print(f"\n加载基础模型: {MODEL_NAME}")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    device_map="auto",
)

# 冻结前参数的统计
total_params = sum(p.numel() for p in model.parameters())
print(f"  总参数量: {total_params:,}")

# ═══════════════════════════════════════════════════
# 4. LoRA 配置 ← 这是 PEFT 的核心！
# ═══════════════════════════════════════════════════

print(f"\n配置 LoRA (r={LORA_R}, alpha={LORA_ALPHA})...")
lora_config = LoraConfig(
    r=LORA_R,                       # 低秩维度
    lora_alpha=LORA_ALPHA,          # 缩放因子
    target_modules=TARGET_MODULES,  # 对哪些层施加 LoRA
    lora_dropout=LORA_DROPOUT,      # Dropout 防过拟合
    bias="none",                    # 不训练 bias
    task_type=TaskType.SEQ_CLS,     # 序列分类任务
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 输出示例: trainable params: 147,458 || all params: 66,947,330 || trainable%: 0.22%

# ═══════════════════════════════════════════════════
# 5. 训练（用 HuggingFace Trainer）
# ═══════════════════════════════════════════════════

print("\n开始训练...")
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    num_train_epochs=NUM_EPOCHS,
    # 评估和保存
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    # 日志
    logging_steps=20,
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    report_to="tensorboard",
    # 精度
    fp16=True,  # 混合精度，显存减半（4090 支持 bf16 但 fp16 兼容性更好）
    # 其他
    remove_unused_columns=False,
    group_by_length=True,  # 相近长度的样本放一起，加速训练
    # 保存最佳模型，不保存所有 checkpoint
    save_total_limit=1,
)


def compute_metrics(eval_pred):
    """计算准确率和 F1"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro"),
    }


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=eval_data,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

trainer.train()

# ═══════════════════════════════════════════════════
# 6. 评估和保存
# ═══════════════════════════════════════════════════

print("\n评估模型...")
eval_results = trainer.evaluate()
print(f"  准确率: {eval_results.get('eval_accuracy', 'N/A'):.4f}")
print(f"  F1: {eval_results.get('eval_f1', 'N/A'):.4f}")
print(f"  Loss: {eval_results.get('eval_loss', 'N/A'):.4f}")

# 保存 LoRA adapter（只保存训练的部分，几 MB）
final_path = os.path.join(OUTPUT_DIR, "final")
model.save_pretrained(final_path)
tokenizer.save_pretrained(final_path)

# 检查保存的文件大小
print(f"\nLoRA adapter 保存至: {final_path}")
total_size = 0
for f in os.listdir(final_path):
    fpath = os.path.join(final_path, f)
    size_mb = os.path.getsize(fpath) / 1024 / 1024
    total_size += size_mb
    if os.path.isfile(fpath):
        print(f"  {f}: {size_mb:.2f} MB")
print(f"  总大小: {total_size:.2f} MB")

print("\n✅ Phase 1 完成！")
print(f"   训练好的 LoRA adapter: {final_path}")
print(f"   用以下命令测试:")
print(f"   python phase1/test_sentiment.py")
