"""
Phase 3: PEFT 变体对比实验
在同一任务上对比 LoRA / DoRA / rsLoRA 的效果差异

使用 Phase 1 的 IMDB 情感分类任务，统一配置，只改变 PEFT 方法
"""
import os
import torch
import numpy as np
from dataclasses import dataclass, field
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
# 配置
# ═══════════════════════════════════════════════════

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "./output/compare-variants"
NUM_TRAIN_SAMPLES = 2000
NUM_EVAL_SAMPLES = 500
MAX_LENGTH = 256
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3

# 对比的配置
# 每种方法的共同参数：r=8, alpha=16
# 区别见 use_dora, use_rslora 参数


@dataclass
class ExperimentConfig:
    """一个实验配置"""
    name: str
    use_dora: bool = False
    use_rslora: bool = False
    description: str = ""


# 定义对比实验列表
EXPERIMENTS = [
    ExperimentConfig(
        name="LoRA (基线)",
        use_dora=False,
        use_rslora=False,
        description="标准 LoRA，缩放 = alpha/r",
    ),
    ExperimentConfig(
        name="DoRA",
        use_dora=True,
        use_rslora=False,
        description="权重分解为方向+幅度，低 rank 时效果更好",
    ),
    ExperimentConfig(
        name="rsLoRA",
        use_dora=False,
        use_rslora=True,
        description="缩放改为 alpha/sqrt(r)，高 rank 时更稳定",
    ),
    ExperimentConfig(
        name="DoRA + rsLoRA",
        use_dora=True,
        use_rslora=True,
        description="两者结合，看是否会更好",
    ),
]

# ═══════════════════════════════════════════════════
# 1. 准备数据（所有实验共享）
# ═══════════════════════════════════════════════════

print("=" * 60)
print("Phase 3: PEFT 变体对比实验")
print("=" * 60)

print("\n加载并预处理 IMDB 数据...")
dataset = load_dataset("imdb")
train_data = dataset["train"].shuffle(seed=42).select(range(NUM_TRAIN_SAMPLES))
eval_data = dataset["test"].shuffle(seed=42).select(range(NUM_EVAL_SAMPLES))

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def tokenize_fn(examples):
    return tokenizer(examples["text"], truncation=True, max_length=MAX_LENGTH)


train_data = train_data.map(tokenize_fn, batched=True)
eval_data = eval_data.map(tokenize_fn, batched=True)

train_data = train_data.rename_column("label", "labels")
eval_data = eval_data.rename_column("label", "labels")
train_data.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
eval_data.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

print(f"  训练: {len(train_data)} 条, 验证: {len(eval_data)} 条")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro"),
    }


# ═══════════════════════════════════════════════════
# 2. 运行对比实验
# ═══════════════════════════════════════════════════

results = {}

for exp in EXPERIMENTS:
    print(f"\n{'=' * 60}")
    print(f"实验: {exp.name}")
    print(f"说明: {exp.description}")
    print(f"DoRA={exp.use_dora}, rsLoRA={exp.use_rslora}")
    print(f"{'=' * 60}")

    # 每次重新加载基础模型（确保起点相同）
    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, device_map="auto"
    )

    # LoRA 配置
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_lin", "v_lin"],
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.SEQ_CLS,
        use_dora=exp.use_dora,
        use_rslora=exp.use_rslora,
    )

    model = get_peft_model(base_model, lora_config)
    print("可训练参数:")
    model.print_trainable_parameters()

    # 训练
    exp_output = os.path.join(OUTPUT_DIR, exp.name.replace(" ", "_").lower())
    training_args = TrainingArguments(
        output_dir=exp_output,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        fp16=True,
        remove_unused_columns=False,
        report_to="none",  # 不记录到 tensorboard（太多实验）
    )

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
    eval_result = trainer.evaluate()

    results[exp.name] = {
        "accuracy": eval_result.get("eval_accuracy", 0),
        "f1": eval_result.get("eval_f1", 0),
        "loss": eval_result.get("eval_loss", float("inf")),
    }

    print(f"\n  {exp.name} 结果:")
    print(f"    准确率: {results[exp.name]['accuracy']:.4f}")
    print(f"    F1: {results[exp.name]['f1']:.4f}")
    print(f"    Loss: {results[exp.name]['loss']:.4f}")

    # 清理 GPU 显存
    del base_model, model, trainer
    torch.cuda.empty_cache()

# ═══════════════════════════════════════════════════
# 3. 结果汇总
# ═══════════════════════════════════════════════════

print("\n" + "=" * 60)
print("📊 对比实验结果汇总")
print("=" * 60)

# 表头
print(f"\n{'方法':<20} {'准确率':<10} {'F1':<10} {'Loss':<10}")
print("-" * 50)

# 找最佳
best_acc = 0
best_name = ""

for name, metrics in results.items():
    print(f"{name:<20} {metrics['accuracy']:.4f}     {metrics['f1']:.4f}     {metrics['loss']:.4f}")
    if metrics["accuracy"] > best_acc:
        best_acc = metrics["accuracy"]
        best_name = name

print("-" * 50)
print(f"\n🏆 最佳: {best_name} (准确率: {best_acc:.4f})")

# 分析
print(f"\n📝 分析:")
print(f"  - 标准 LoRA (基线): 提供基准参考")
print(f"  - DoRA: 通常在低 rank (r<=8) 时优于 LoRA，权重分解有助于学习方向性变化")
print(f"  - rsLoRA: 在高 rank (r>=16) 时训练更稳定，避免了梯度爆炸")
print(f"  - 两者结合: 可能互补，也可能冲突，取决于具体任务")

print(f"\n✅ Phase 3 完成！")
print(f"   各实验的模型保存在: {OUTPUT_DIR}/")

# ═══════════════════════════════════════════════════
# 4. 扩展：不同 r 值的 DoRA 实验（可选）
# ═══════════════════════════════════════════════════

print(f"\n{'=' * 60}")
print(f"可选扩展: DoRA 在不同 r 值下的表现")
print(f"{'=' * 60}")
print("如果你想继续深入，可以修改 EXPERIMENTS 列表加入不同 r 值的对比：")
print("  LoraConfig(r=4, use_dora=True)  # 极低 rank")
print("  LoraConfig(r=8, use_dora=True)  # 标准 rank")
print("  LoraConfig(r=16, use_dora=True) # 中等 rank")
print("  LoraConfig(r=32, use_dora=True) # 高 rank")
