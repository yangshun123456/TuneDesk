#!/usr/bin/env python3
"""单次模型加载与生成脚本，用于基座与 LoRA Adapter 严格顺序对比测试。

所有结构化输出以单行 JSON 写入 stdout（event: result | error），
第三方库打印统一重定向到 stderr。
"""

import argparse
import inspect
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_REAL_STDOUT = sys.stdout
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)


def emit(payload: Dict[str, Any]) -> None:
    """向原始 stdout 输出单行 JSON 结果。"""
    _REAL_STDOUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()


def split_reasoning(raw_text: str) -> Tuple[str, str]:
    """拆分 <think>...</think> 推理链内容与最终正文，兼容被 max_tokens 截断的未闭合标签。"""
    if not raw_text:
        return "", ""

    reasoning_parts: List[str] = []

    def _collect(match: re.Match) -> str:
        chunk = (match.group(1) or "").strip()
        if chunk:
            reasoning_parts.append(chunk)
        return ""

    cleaned = _THINK_BLOCK_RE.sub(_collect, raw_text)

    open_match = _THINK_OPEN_RE.search(cleaned)
    if open_match:
        tail = cleaned[open_match.end() :].strip()
        if tail:
            reasoning_parts.append(tail)
        cleaned = cleaned[: open_match.start()]

    return cleaned.strip(), "\n\n".join(reasoning_parts).strip()


def build_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    """优先使用 tokenizer 的 chat_template 构造对话提示词，失败时回退简单拼接。"""
    messages: List[Dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    has_template = bool(
        hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None)
    )
    if has_template:
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str):
                return rendered
        except Exception as exc:
            sys.stderr.write(f"[compare_helper] apply_chat_template 失败，已回退拼接: {exc}\n")

    if system_prompt and system_prompt.strip():
        return f"{system_prompt.strip()}\n\n{user_prompt}"
    return user_prompt


def count_tokens(tokenizer: Any, text: str) -> int:
    if not text:
        return 0
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
            return len(ids)
        except Exception:
            pass
    return len(text.split())


def build_generate_kwargs(generate_fn: Any, temp: float, max_tokens: int) -> Dict[str, Any]:
    """兼容不同版本 mlx_lm.generate 的采样参数签名（含 **kwargs 转发到 stream_generate）。"""
    kwargs: Dict[str, Any] = {"max_tokens": max_tokens}
    try:
        params = inspect.signature(generate_fn).parameters
    except (TypeError, ValueError):
        params = {}

    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    if "verbose" in params:
        kwargs["verbose"] = False

    if "sampler" in params or has_var_kw:
        try:
            from mlx_lm.sample_utils import make_sampler  # type: ignore

            kwargs["sampler"] = make_sampler(temp=temp)
            return kwargs
        except Exception as exc:
            sys.stderr.write(f"[compare_helper] make_sampler 不可用，尝试回退 temp 参数: {exc}\n")

    if "temp" in params or has_var_kw:
        kwargs["temp"] = temp

    return kwargs


def run_compare_mlx(args: argparse.Namespace) -> None:
    try:
        from mlx_lm import generate, load  # type: ignore
    except ImportError:
        emit(
            {
                "event": "error",
                "message": "未安装 mlx_lm：请先在「环境设置」中安装或修复 MLX 运行环境。",
            }
        )
        sys.exit(1)

    model_path = os.path.expanduser(args.model.strip())
    adapter_path = os.path.expanduser(args.adapter.strip()) if args.adapter else None

    if adapter_path:
        model, tokenizer = load(model_path, adapter_path=adapter_path)
    else:
        model, tokenizer = load(model_path)

    rendered_prompt = build_prompt(tokenizer, args.system or "", args.prompt)
    gen_kwargs = build_generate_kwargs(generate, float(args.temp), int(args.max_tokens))

    t0 = time.perf_counter()
    raw_output = generate(model, tokenizer, prompt=rendered_prompt, **gen_kwargs)
    elapsed = max(0.0, time.perf_counter() - t0)

    if not isinstance(raw_output, str):
        raw_output = str(raw_output)

    tok_count = count_tokens(tokenizer, raw_output)
    duration_ms = int(round(elapsed * 1000))
    tok_per_sec = round(tok_count / elapsed, 2) if elapsed > 0 else 0.0
    text, reasoning = split_reasoning(raw_output)

    emit(
        {
            "event": "result",
            "text": text,
            "reasoning": reasoning,
            "duration_ms": duration_ms,
            "tok_per_sec": tok_per_sec,
        }
    )


def detect_bf16_support(torch_mod: Any, provider: str) -> bool:
    """统一探测当前 PyTorch 后端是否支持 bf16。"""
    prov = (provider or "").strip().lower()
    if prov in ("cuda", "rocm"):
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is None or not bool(cuda_mod.is_available()):
            return False
        fn = getattr(cuda_mod, "is_bf16_supported", None)
        if not callable(fn):
            return False
        try:
            return bool(fn())
        except Exception:
            return False
    if prov == "xpu":
        xpu_mod = getattr(torch_mod, "xpu", None)
        if xpu_mod is None or not bool(xpu_mod.is_available()):
            return False
        fn = getattr(xpu_mod, "is_bf16_supported", None)
        if not callable(fn):
            return True
        try:
            return bool(fn())
        except Exception:
            return False
    return False


def resolve_torch_dtype(torch_mod: Any, provider: str) -> Any:
    """根据统一 bf16 探测结果返回对比推理 dtype。"""
    prov = (provider or "cpu").strip().lower()
    if prov == "cpu":
        return torch_mod.float32
    if prov == "directml":
        return torch_mod.float16
    return torch_mod.bfloat16 if detect_bf16_support(torch_mod, prov) else torch_mod.float16


def _resolve_torch_device(torch_mod: Any, provider: str, gpu_index: int) -> Tuple[Any, str]:
    prov = (provider or "").strip().lower()
    idx = max(0, int(gpu_index or 0))
    if not prov:
        if torch_mod.cuda.is_available():
            return torch_mod.device(f"cuda:{idx}"), "cuda"
        return torch_mod.device("cpu"), "cpu"
    if prov in ("cuda", "rocm"):
        return torch_mod.device(f"cuda:{idx}"), prov
    if prov == "xpu":
        return torch_mod.device(f"xpu:{idx}"), "xpu"
    if prov == "directml":
        import torch_directml  # type: ignore

        return torch_directml.device(idx), "directml"
    return torch_mod.device("cpu"), "cpu"


def run_compare_torch(args: argparse.Namespace) -> None:
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError:
        emit(
            {
                "event": "error",
                "message": "未安装 torch/transformers：请先在「环境设置」中安装或修复 PyTorch 运行环境。",
            }
        )
        sys.exit(1)

    model_path = os.path.expanduser(args.model.strip())
    adapter_path = os.path.expanduser(args.adapter.strip()) if args.adapter else None
    device, provider = _resolve_torch_device(torch, args.provider, args.gpu_index)

    torch_dtype = resolve_torch_dtype(torch, provider)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    if adapter_path:
        try:
            from peft import PeftModel  # type: ignore
        except ImportError:
            emit(
                {
                    "event": "error",
                    "message": "未安装 peft：无法加载 LoRA Adapter 进行对比推理。",
                }
            )
            sys.exit(1)
        model = PeftModel.from_pretrained(model, adapter_path)

    model = model.to(device)
    model.eval()

    rendered_prompt = build_prompt(tokenizer, args.system or "", args.prompt)
    inputs = tokenizer(rendered_prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    input_len = int(input_ids.shape[1])

    temp = float(args.temp)
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": int(args.max_tokens),
        "do_sample": temp > 0.0,
    }
    if temp > 0.0:
        gen_kwargs["temperature"] = temp
    if tokenizer.pad_token_id is not None:
        gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
    if attention_mask is not None:
        gen_kwargs["attention_mask"] = attention_mask

    t0 = time.perf_counter()
    with torch.inference_mode():
        try:
            output_ids = model.generate(input_ids, **gen_kwargs)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if provider == "directml" and torch_dtype == torch.float16 and ("half" in msg or "float16" in msg or "fp16" in msg):
                sys.stderr.write("[compare_helper] DirectML fp16 推理失败，回退 fp32 重试。\n")
                model = model.to(dtype=torch.float32)
                output_ids = model.generate(input_ids, **gen_kwargs)
            else:
                raise
    elapsed = max(0.0, time.perf_counter() - t0)

    generated_ids = output_ids[0][input_len:]
    tok_count = int(generated_ids.shape[0])
    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True)
    if not isinstance(raw_output, str):
        raw_output = str(raw_output)

    duration_ms = int(round(elapsed * 1000))
    tok_per_sec = round(tok_count / elapsed, 2) if elapsed > 0 else 0.0
    text, reasoning = split_reasoning(raw_output)

    emit(
        {
            "event": "result",
            "text": text,
            "reasoning": reasoning,
            "duration_ms": duration_ms,
            "tok_per_sec": tok_per_sec,
        }
    )


def run_compare(args: argparse.Namespace) -> None:
    if getattr(args, "backend", "mlx") == "torch":
        run_compare_torch(args)
        return
    run_compare_mlx(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="单次加载模型并生成对比结果（支持 MLX 与 PyTorch）")
    parser.add_argument("--model", required=True, help="底座模型本地路径")
    parser.add_argument("--adapter", default=None, help="可选 LoRA Adapter 目录路径")
    parser.add_argument("--system", default="", help="可选 system prompt")
    parser.add_argument("--prompt", required=True, help="用户输入提示词")
    parser.add_argument("--temp", type=float, default=0.7, help="采样温度")
    parser.add_argument("--max-tokens", type=int, default=512, help="最大生成 token 数")
    parser.add_argument("--backend", choices=("mlx", "torch"), default="mlx", help="推理后端（默认 mlx）")
    parser.add_argument("--provider", default="", help="PyTorch 计算后端（cuda|xpu|rocm|directml|cpu）")
    parser.add_argument("--gpu-index", type=int, default=0, help="PyTorch GPU 设备序号")
    return parser


def main() -> int:
    # 将第三方库 stdout 杂项输出统一重定向至 stderr，保证 stdout 仅输出结构化 JSON 行
    sys.stdout = sys.stderr
    parser = build_parser()
    args = parser.parse_args()
    try:
        run_compare(args)
        return 0
    except KeyboardInterrupt:
        emit({"event": "error", "message": "对比推理已取消。"})
        return 130
    except SystemExit:
        raise
    except Exception as exc:
        emit({"event": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
