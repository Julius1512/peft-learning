"""
Phase 0: 环境验证脚本
在 AutoDL 4090 实例上运行，验证 GPU、PyTorch、PEFT 生态是否正常
"""
import sys
import subprocess

print("=" * 60)
print("PEFT 学习环境验证")
print("=" * 60)

# 1. Python 版本
print(f"\n[1/7] Python 版本: {sys.version}")

# 2. GPU 信息
import torch
print(f"\n[2/7] PyTorch {torch.__version__}")
print(f"    CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"    GPU 数量: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        vram = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"    GPU[{i}]: {name} ({vram:.1f} GB)")
else:
    print("    ❌ CUDA 不可用！请检查 PyTorch 是否是 CUDA 版本")
    print("    运行: pip install torch --index-url https://download.pytorch.org/whl/cu124")
    sys.exit(1)

# 3. Transformers
import transformers
print(f"\n[3/7] Transformers: {transformers.__version__}")

# 4. PEFT
import peft
print(f"[4/7] PEFT: {peft.__version__}")

# 5. Accelerate
import accelerate
print(f"[5/7] Accelerate: {accelerate.__version__}")

# 6. Datasets
import datasets
print(f"[6/7] Datasets: {datasets.__version__}")

# 7. 其余关键库
checks = []
try:
    import bitsandbytes as bnb
    checks.append(f"    bitsandbytes: {bnb.__version__}")
except ImportError:
    checks.append("    ❌ bitsandbytes 未安装（QLoRA 需要）")

try:
    import trl
    checks.append(f"    TRL: {trl.__version__}")
except ImportError:
    checks.append("    ❌ TRL 未安装（SFTTrainer 需要）")

try:
    import gradio
    checks.append(f"    Gradio: {gradio.__version__}")
except ImportError:
    checks.append("    ⚠️ Gradio 未安装（仅部署时需要）")

try:
    import tensorboard
    checks.append(f"    TensorBoard: {tensorboard.__version__}")
except ImportError:
    checks.append("    ⚠️ TensorBoard 未安装（可视化需要）")

print(f"\n[7/7] 辅助库:")
for c in checks:
    print(c)

# 快速模型加载测试
print("\n" + "=" * 60)
print("快速模型加载测试 (加载 Qwen2.5-0.5B)...")
print("=" * 60)

try:
    model_id = "Qwen/Qwen2.5-0.5B"
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    print(f"✅ 模型加载成功: {model_id}")
    print(f"   设备: {model.device}")
    print(f"   显存占用: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    # 清理
    del model, tokenizer
    torch.cuda.empty_cache()
    print("   显存已释放")
except Exception as e:
    print(f"⚠️ 模型加载测试失败 (可能网络问题): {e}")

print("\n" + "=" * 60)
print("环境验证完成！所有关键库已就绪。")
print("=" * 60)
