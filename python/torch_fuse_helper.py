#!/usr/bin/env python3
"""PyTorch/PEFT 模型融合脚本：在 CPU 上合并 LoRA Adapter 并导出完整权重与分词器文件。

所有进度与结果以单行 JSON 写入 stdout（event: progress | done | error），
第三方库输出统一重定向至 stderr。
"""

import argparse
import json
import os
import shutil
import sys
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_REAL_STDOUT = sys.stdout

_DTYPE_ALIASES = {
    "fp16": "fp16",
    "float16": "fp16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp32": "fp32",
    "float32": "fp32",
}

_EXTRA_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
)


def emit_event(event: str, **fields: Any) -> Dict[str, Any]:
    """向原始 stdout 输出单行结构化 JSON 事件并立即刷新。"""
    payload: Dict[str, Any] = {"event": event}
    payload.update(fields)
    stream = _REAL_STDOUT if _REAL_STDOUT is not None else sys.stdout
    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()
    return payload


def normalize_fuse_dtype(value: str) -> str:
    """规范化导出权重精度字符串（fp16 / bf16 / fp32）。"""
    key = str(value or "fp16").strip().lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"不支持的融合精度：{value}（可选 fp16、bf16、fp32）。")
    return _DTYPE_ALIASES[key]


def copy_extra_tokenizer_files(src_dir: str, dst_dir: str) -> List[str]:
    """补齐目标目录缺失的分词器与生成配置文件，不覆盖已由 save_pretrained 写入的文件。"""
    copied: List[str] = []
    if not src_dir or not os.path.isdir(src_dir):
        return copied
    os.makedirs(dst_dir, exist_ok=True)
    for filename in _EXTRA_TOKENIZER_FILES:
        src = os.path.join(src_dir, filename)
        dst = os.path.join(dst_dir, filename)
        if os.path.isfile(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            copied.append(filename)
    return copied


def run_fuse(args: argparse.Namespace) -> None:
    dtype_key = normalize_fuse_dtype(args.dtype)
    model_path = os.path.expanduser(args.model.strip())
    save_path = os.path.expanduser(args.save_path.strip())
    adapter_path = os.path.expanduser(args.adapter_path.strip()) if args.adapter_path else ""

    if not os.path.isdir(model_path):
        raise ValueError(f"未找到底座模型目录：{model_path}")
    if adapter_path and not os.path.isdir(adapter_path):
        raise ValueError(f"未找到 Adapter 目录：{adapter_path}")

    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"缺少 PyTorch 融合依赖（torch/transformers）：{exc}，请先在「环境设置」中安装或修复运行时环境。"
        ) from exc

    dtype_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map[dtype_key]

    emit_event("progress", progress=0.1, message=f"正在 CPU 上加载底座模型（{dtype_key}）...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )

    if adapter_path:
        try:
            from peft import PeftModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(f"未安装 peft，无法合并 LoRA Adapter：{exc}") from exc
        emit_event("progress", progress=0.4, message="正在加载并合并 PEFT LoRA Adapter...")
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    os.makedirs(save_path, exist_ok=True)
    emit_event("progress", progress=0.7, message="正在保存融合后的模型权重...")
    model.save_pretrained(save_path, safe_serialization=True)

    emit_event("progress", progress=0.9, message="正在保存分词器与配置文件...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    tokenizer.save_pretrained(save_path)
    copy_extra_tokenizer_files(model_path, save_path)

    emit_event("done", save_path=save_path, dtype=dtype_key)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="在 CPU 上合并 PyTorch/PEFT LoRA Adapter 并导出完整模型")
    parser.add_argument("--model", required=True, help="底座模型本地目录")
    parser.add_argument("--save-path", required=True, help="导出融合模型的目标目录")
    parser.add_argument("--adapter-path", default="", help="可选 PEFT Adapter 目录路径")
    parser.add_argument("--dtype", default="fp16", help="导出权重精度（fp16|bf16|fp32）")
    return parser


def main() -> int:
    # 将第三方库 stdout 杂项输出统一重定向至 stderr，保证 stdout 仅输出结构化 JSON 行。
    sys.stdout = sys.stderr
    parser = build_parser()
    args = parser.parse_args()
    try:
        run_fuse(args)
        return 0
    except KeyboardInterrupt:
        emit_event("error", message="模型融合已取消。")
        return 130
    except SystemExit:
        raise
    except Exception as exc:
        emit_event("error", message=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
