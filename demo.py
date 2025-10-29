"""
demo.py
本脚本演示如何从本地目录加载 `model.safetensors` 及本地 tokenizer 文件，进行一次简单生成。

假设仓库根目录包含：
 - model.safetensors
 - config.json
 - tokenizer.json / tokenizer_config.json / special_tokens_map.json

用法示例：
  python demo.py --model-dir . --prompt "你好，介绍一下机器学习。" --max-new-tokens 128

说明：脚本会自动选择 GPU（CUDA）或 CPU。若要在没有 GPU 的机器上节省内存，请降低 `--max-new-tokens` 或在更小 batch 下运行。
"""

import argparse
import os
import sys
from typing import Optional

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
except Exception as e:
    print("缺少依赖：请先安装 transformers 和 torch。示例：pip install transformers torch safetensors" , file=sys.stderr)
    raise


def load_tokenizer(model_dir: str):
    # AutoTokenizer 会自动从目录中寻找 tokenizer.json / vocab 等文件
    return AutoTokenizer.from_pretrained(model_dir, use_fast=False)


def load_model(model_dir: str, device: str):
    # 选择合适的 dtype
    dtype = torch.float16 if device == "cuda" and torch.cuda.is_available() else torch.float32

    # low_cpu_mem_usage 有助于在 CPU 上加载大型模型
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    if device == "cuda" and torch.cuda.is_available():
        model = model.to("cuda")

    return model


def generate_text(
    model,
    tokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True,
    repetition_penalty: float = 1.0,
):
    inputs = tokenizer(prompt, return_tensors="pt")

    if device == "cuda" and torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    # 使用 torch.inference_mode() 来减少显存峰值（PyTorch >=1.9）
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return text


def main():
    parser = argparse.ArgumentParser(description="本地 model.safetensors 推理 demo")
    parser.add_argument("--model-dir", type=str, default="./deepseek-r1-1.5b-merged", help="本地模型目录（包含 model.safetensors 与 config/tokenizer 文件）")
    parser.add_argument("--prompt", type=str, default=" organize gather task at two locations: (120,120), (80,200). Deploy 20 agents in 30 seconds for each task", help="输入提示词")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="生成的最大 token 数")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--no-sample", dest="do_sample", action="store_false", help="禁用采样（使用贪心/束搜索）")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto", help="选择设备，auto=自动选择")

    args = parser.parse_args()

    model_dir = args.model_dir
    if not os.path.isdir(model_dir):
        print(f"模型目录不存在：{model_dir}", file=sys.stderr)
        sys.exit(1)

    # 设备选择
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"加载 tokenizer 从: {model_dir}")
    tokenizer = load_tokenizer(model_dir)

    print(f"加载模型（可能需要一些时间），目标设备: {device}")
    model = load_model(model_dir, device)

    print("开始生成...\n")
    out = generate_text(
        model,
        tokenizer,
        args.prompt,
        device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.do_sample,
    )

    print("--- 生成结果 ---")
    print(out)


if __name__ == "__main__":
    main()