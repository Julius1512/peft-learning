"""
Phase Final: Gradio 对话应用部署
将 Phase 2 训练好的 QLoRA 模型包装成交互式 Web 应用

在 AutoDL 上运行:
  python deploy/chat_app.py --port 6006
  然后在浏览器访问 AutoDL 提供的公网地址

如果想分享给朋友（临时公网链接）:
  python deploy/chat_app.py --share
"""
import argparse
import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)
from threading import Thread
import gradio as gr

# ═══════════════════════════════════════════════════
# 0. 命令行参数
# ═══════════════════════════════════════════════════

parser = argparse.ArgumentParser(description="PEFT Chat Demo")
parser.add_argument("--adapter", type=str, default="./output/qwen-chat-qlora/final",
                    help="LoRA adapter 路径")
parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
                    help="基础模型名称")
parser.add_argument("--port", type=int, default=7860,
                    help="服务端口")
parser.add_argument("--share", action="store_true",
                    help="生成临时公网链接")
parser.add_argument("--max-tokens", type=int, default=512,
                    help="最大生成长度")
parser.add_argument("--temperature", type=float, default=0.7,
                    help="生成温度")
args = parser.parse_args()

# ═══════════════════════════════════════════════════
# 1. 加载模型（启动时加载一次）
# ═══════════════════════════════════════════════════

print("🤖 加载模型...")

# 4-bit 量化加载
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

print(f"   基础模型: {args.base_model}")
base_model = AutoModelForCausalLM.from_pretrained(
    args.base_model,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

print(f"   LoRA adapter: {args.adapter}")
model = PeftModel.from_pretrained(base_model, args.adapter)
model.eval()

tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

vram_used = torch.cuda.memory_allocated() / 1e9
print(f"   显存占用: {vram_used:.2f} GB")
print("✅ 模型加载完成！")

# ═══════════════════════════════════════════════════
# 2. 对话生成函数
# ═══════════════════════════════════════════════════

SYSTEM_PROMPT = "你是一个有用且友好的AI助手。"


def generate_response(message, history):
    """
    Gradio ChatInterface 回调函数
    message: 当前用户消息 (str)
    history: 对话历史 [(user_msg, bot_msg), ...]
    """
    # 构建 ChatML 格式消息
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for user_msg, bot_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": bot_msg})

    messages.append({"role": "user", "content": message})

    # 使用 Qwen 的 chat template
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        # fallback: 简单拼接
        text = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                text += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                text += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        text += "<|im_start|>assistant\n"

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    # 流式生成
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=0.9,
        repetition_penalty=1.05,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        streamer=streamer,
    )

    # 在独立线程中生成
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # 逐 token 返回
    partial_response = ""
    for new_text in streamer:
        partial_response += new_text
        yield partial_response


# ═══════════════════════════════════════════════════
# 3. Gradio 界面
# ═══════════════════════════════════════════════════

# 自定义 CSS
custom_css = """
.gradio-container {
    max-width: 800px !important;
    margin: auto !important;
}
.chatbot {
    height: 500px !important;
}
.title {
    text-align: center;
    font-size: 1.5em;
    font-weight: bold;
    margin-bottom: 0.5em;
}
.subtitle {
    text-align: center;
    color: #666;
    margin-bottom: 1em;
}
"""

with gr.Blocks(
    css=custom_css,
    title="PEFT 微调助手",
    theme=gr.themes.Soft(),
) as demo:
    gr.HTML("""
    <div class="title">🤖 PEFT 微调中文助手</div>
    <div class="subtitle">
        基于 Qwen2.5 + QLoRA 微调 | 训练平台: AutoDL RTX 4090
    </div>
    """)

    chatbot = gr.Chatbot(
        label="对话",
        height=500,
        placeholder="你好！我是经过 PEFT 微调的 AI 助手，请问有什么可以帮助你的？",
    )

    with gr.Row():
        msg = gr.Textbox(
            label="输入你的问题",
            placeholder="在这里输入...",
            scale=8,
        )
        submit_btn = gr.Button("发送", variant="primary", scale=1)

    with gr.Row():
        clear_btn = gr.ClearButton([msg, chatbot], value="清除对话")
        stop_btn = gr.Button("停止生成", variant="stop", scale=1)

    # 高级参数（折叠面板）
    with gr.Accordion("⚙️ 生成参数", open=False):
        temperature_slider = gr.Slider(
            minimum=0.1, maximum=2.0, value=args.temperature, step=0.1,
            label="Temperature (温度)", info="越高越随机，越低越确定"
        )
        max_tokens_slider = gr.Slider(
            minimum=64, maximum=2048, value=args.max_tokens, step=64,
            label="Max Tokens (最大长度)", info="生成回复的最大 token 数"
        )
        top_p_slider = gr.Slider(
            minimum=0.1, maximum=1.0, value=0.9, step=0.05,
            label="Top-P", info="核采样阈值"
        )

    # 示例问题
    gr.Examples(
        examples=[
            "你好！请简单介绍一下自己",
            "请用Python写一个二分查找算法",
            "解释一下什么是机器学习中的过拟合",
            "写一首关于春天的七言绝句",
            "帮我翻译成英文：人工智能正在改变世界",
        ],
        inputs=msg,
        label="💡 试试这些问题",
    )

    # 事件绑定
    def update_temp(value):
        global args
        args.temperature = value

    def update_max_tokens(value):
        global args
        args.max_tokens = int(value)

    temperature_slider.change(update_temp, temperature_slider, None)
    max_tokens_slider.change(update_max_tokens, max_tokens_slider, None)

    # 发送消息
    msg.submit(
        generate_response,
        inputs=[msg, chatbot],
        outputs=[chatbot],
    ).then(lambda: "", None, msg)

    submit_btn.click(
        generate_response,
        inputs=[msg, chatbot],
        outputs=[chatbot],
    ).then(lambda: "", None, msg)

    # 停止生成
    stop_btn.click(None, None, None, cancels=[msg.submit, submit_btn.click])

# ═══════════════════════════════════════════════════
# 4. 启动服务
# ═══════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"\n{'=' * 60}")
    print(f"启动 Gradio 服务...")
    print(f"  本地地址: http://localhost:{args.port}")
    if args.share:
        print(f"  公网链接: 将自动生成（临时有效72小时）")
    print(f"  按 Ctrl+C 停止服务")
    print(f"{'=' * 60}\n")

    demo.queue(max_size=10).launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        show_error=True,
    )
