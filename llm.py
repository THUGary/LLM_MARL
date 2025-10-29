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

def llm_task_parse(text: str) -> Optional[dict]:
    """
    尝试从 LLM 输出文本中提取任务 dict。
    支持 Python 字典语法或 JSON 语法。
    返回解析出的 dict，或 None（解析失败）。
    """        
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_dir = "./deepseek-r1-1.5b-merged"
    print(f"加载 tokenizer 从: {model_dir}")
    tokenizer = load_tokenizer(model_dir)

    print(f"加载模型（可能需要一些时间），目标设备: {device}")
    model = load_model(model_dir, device)

    out = generate_text(
        model,
        tokenizer,
        text,
        device
    )

    # 尝试提取第一个大括号包围的块
    import ast
    import json
    def find_first_brace_block(s):
        start = s.find('{')
        if start == -1:
            return None
        depth = 0
        for i in range(start, len(s)):
            if s[i] == '{':
                depth += 1
            elif s[i] == '}':
                depth -= 1
                if depth == 0:
                    return s[start:i+1]
        return None

    candidate = find_first_brace_block(out)
    print("尝试解析的候选任务块：", candidate)
    if candidate:
        try:
            return ast.literal_eval(candidate)
        except Exception:
            # last resort: try to coerce single quotes to double and json.loads
            try:
                json_like = candidate.replace("'", '"')
                return json.loads(json_like)
            except Exception:
                pass

    # couldn't parse
    return None