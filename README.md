# PEFT 参数高效微调学习项目

> 🎯 系统学习 PEFT (Parameter-Efficient Fine-Tuning) 完整流程
>
> 🖥️ 平台: AutoDL RTX 4090 (24GB)
>
> 📚 方式: 项目驱动，从零到部署

## 项目结构

```
project/
├── verify_env.py                  # Phase 0: 环境验证
├── phase1/
│   ├── train_sentiment_lora.py    # 情感分类 LoRA 训练
│   └── test_sentiment.py          # 推理测试
├── phase2/
│   ├── train_chat_qlora.py        # 中文对话 QLoRA 训练 (核心)
│   ├── test_chat.py               # 交互式对话推理
│   └── training_data.json         # 训练数据示例
├── phase3/
│   └── compare_lora_variants.py   # LoRA/DoRA/rsLoRA 对比
├── phase4/
│   ├── train_vlm_lora.py          # VLM 多模态微调
│   └── vlm_training_data.json     # VLM 数据示例
├── deploy/
│   └── chat_app.py                # Gradio 部署
├── adapters/                      # 保存的 LoRA 权重
└── README.md
```

## 快速开始

### 1. 环境配置 (Phase 0)

在 AutoDL 上创建 RTX 4090 实例后:

```bash
cd /root/autodl-tmp
git clone <this-repo>
cd project1

# 安装依赖
pip install -U transformers accelerate peft datasets bitsandbytes trl
pip install -U gradio tensorboard scipy einops sentencepiece modelscope

# 国内加速
export HF_ENDPOINT=https://hf-mirror.com

# 验证环境
python verify_env.py
```

### 2. 按顺序学习

| 步骤 | 命令 | 预计时间 | 关键产出 |
|------|------|---------|---------|
| Phase 1 | `python phase1/train_sentiment_lora.py` | 10分钟 | 理解 LoRA 核心概念 |
| Phase 2 | `python phase2/train_chat_qlora.py` | 4-8小时 | 自定义对话模型 |
| Phase 3 | `python phase3/compare_lora_variants.py` | 1-2小时 | 对比实验报告 |
| Phase 4 | `python phase4/train_vlm_lora.py` | 3-6小时 | 图片问答模型 |
| 部署 | `python deploy/chat_app.py --share` | 即时 | 可分享的 Web 应用 |

### 3. 成本预估

总计约 **15-25 GPU小时**，按 4090 每小时 1.5-2 元 = **30-50 元**

### 4. 省钱技巧

- 代码提前在本地写好，上传即跑
- 跑完一个 Phase 立刻关实例
- 数据集用 ModelScope 下载（国内更快）
- 先跑通小模型 (3B)，再挑战大模型 (7B/14B)

## 关键概念速查

### LoRA (Low-Rank Adaptation)
```
全量微调:  W' = W + ΔW          (ΔW 满秩, 参数多)
LoRA 微调: W' = W + B·A         (B,A 低秩, 参数极少)

关键参数:
  r      - 低秩维度 (越大越强)
  alpha  - 缩放因子 (实际缩放 = alpha/r)
  target_modules - 对哪些层施加 LoRA
```

### QLoRA (Quantized LoRA)
```
LoRA + 4-bit NF4 量化
  → 模型权重: FP16→4-bit (省 75%)
  → LoRA 矩阵: 照常训练 (FP16)
  → 双重量化: 再省 ~0.5GB
```

### DoRA (Weight-Decomposed LoRA)
```
W' = m * (W + B·A) / ||W + B·A||
     ↑ 幅度(可学)  ↑ 方向(LoRA学)
在低 rank 时效果更好
```

## 常用命令

```bash
# 监控显存
watch -n 1 nvidia-smi

# 查看 TensorBoard
tensorboard --logdir ./output --port 6006

# 后台训练
nohup python phase2/train_chat_qlora.py > train.log 2>&1 &

# 查看训练日志
tail -f train.log

# Gradio 公网分享
python deploy/chat_app.py --share
```

## 参考资料

- [LoRA 论文](https://arxiv.org/abs/2106.09685)
- [QLoRA 论文](https://arxiv.org/abs/2305.14314)
- [PEFT 文档](https://huggingface.co/docs/peft)
- [TRL 文档](https://huggingface.co/docs/trl)
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) - 全能微调框架
