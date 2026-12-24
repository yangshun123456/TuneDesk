#!/usr/bin/env python3
"""Tokenizer 辅助脚本：统计 JSONL token 长度分布与渲染 chat template 预览。

所有输出以单个 JSON 对象写入 stdout，第三方库产生的杂项打印统一重定向到 stderr。
"""

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

# 必须在导入 transformers 之前关闭遥测与多进程分词告警
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_REAL_STDOUT = sys.stdout


def emit_json(payload: Dict[str, Any]) -> None:
    """向原始 stdout 输出单个干净 JSON 对象。"""
    _REAL_STDOUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()


def load_tokenizer(model_path: str):
    target = model_path.strip()
    if target.startswith("~") or os.path.exists(os.path.expanduser(target)):
        target = os.path.expanduser(target)
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError:
        emit_json(
            {
                "error": "未安装 transformers：请先在「环境设置」中安装或修复 MLX 运行环境。"
            }
        )
        sys.exit(1)
    return AutoTokenizer.from_pretrained(target, trust_remote_code=False)


def _fallback_format_messages(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for msg in messages:
        role = str(msg.get("role", ""))
        content = str(msg.get("content", ""))
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def render_row(
    tokenizer: Any, row: Dict[str, Any]
) -> Tuple[str, str, int, bool, Optional[str]]:
    """根据行 schema 渲染文本并计算 token 数。

    返回: (format_type, rendered, token_count, used_fallback, warning)
    """
    if "messages" in row:
        messages = row["messages"]
        if not isinstance(messages, list) or len(messages) == 0:
            raise ValueError("missing required field or invalid messages array")
        has_template = bool(
            hasattr(tokenizer, "apply_chat_template")
            and getattr(tokenizer, "chat_template", None)
        )
        if has_template:
            try:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                token_ids = tokenizer.encode(rendered, add_special_tokens=False)
                return "messages", rendered, len(token_ids), False, None
            except Exception as exc:
                rendered = _fallback_format_messages(messages)
                token_ids = tokenizer.encode(rendered, add_special_tokens=True)
                return (
                    "messages",
                    rendered,
                    len(token_ids),
                    True,
                    f"apply_chat_template 失败，已回退简易拼接: {exc}",
                )
        rendered = _fallback_format_messages(messages)
        token_ids = tokenizer.encode(rendered, add_special_tokens=True)
        return (
            "messages",
            rendered,
            len(token_ids),
            True,
            "当前模型未配置 chat_template，已回退为 role: content 简易预览。",
        )

    if "text" in row:
        text = row["text"]
        if not isinstance(text, str):
            raise ValueError("invalid text field: expected string")
        token_ids = tokenizer.encode(text, add_special_tokens=True)
        return "text", text, len(token_ids), False, None

    if "prompt" in row and "completion" in row:
        prompt = row["prompt"]
        completion = row["completion"]
        if not isinstance(prompt, str) or not isinstance(completion, str):
            raise ValueError("invalid prompt/completion fields: expected string")
        rendered = prompt + completion
        token_ids = tokenizer.encode(rendered, add_special_tokens=True)
        return "prompt_completion", rendered, len(token_ids), False, None

    raise ValueError("missing required field: expected messages, text, or prompt+completion")


def iter_jsonl_rows(data_file: str):
    """按 UTF-8-SIG 读取 JSONL（自动去除首行 BOM），跳过空行并保留真实 1-based 行号。"""
    with open(data_file, "r", encoding="utf-8-sig") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSONDecodeError at line {line_no}: {exc.msg}"
                ) from exc
            if not isinstance(obj, dict):
                raise ValueError(f"invalid json object at line {line_no}")
            yield line_no, obj


def percentile_int(sorted_vals: List[int], p: float) -> int:
    """对已排序非空整数列表使用线性插值计算百分位。"""
    n = len(sorted_vals)
    if n == 0:
        return 0
    if n == 1:
        return int(sorted_vals[0])
    rank = (p / 100.0) * (n - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return int(sorted_vals[low])
    frac = rank - low
    val = sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac
    return int(round(val))


def cmd_stats(args: argparse.Namespace) -> None:
    max_seq = max(1, int(args.max_seq))
    tokenizer = load_tokenizer(args.model)

    lengths: List[int] = []
    over_limit = 0
    used_fallback = False

    for line_no, row in iter_jsonl_rows(args.data_file):
        try:
            _, _, tok_len, fallback, _ = render_row(tokenizer, row)
        except Exception as exc:
            raise ValueError(f"jsonl error at line {line_no}: {exc}") from exc
        if fallback:
            used_fallback = True
        lengths.append(tok_len)
        if tok_len > max_seq:
            over_limit += 1

    if not lengths:
        emit_json(
            {
                "count": 0,
                "min": 0,
                "p50": 0,
                "p95": 0,
                "max": 0,
                "mean": 0.0,
                "max_seq": max_seq,
                "over_limit_count": 0,
                "over_limit_ratio": 0.0,
                "used_fallback_template": False,
            }
        )
        return

    lengths.sort()
    count = len(lengths)
    mean_val = sum(lengths) / float(count)
    emit_json(
        {
            "count": count,
            "min": int(lengths[0]),
            "p50": percentile_int(lengths, 50.0),
            "p95": percentile_int(lengths, 95.0),
            "max": int(lengths[-1]),
            "mean": round(mean_val, 2),
            "max_seq": max_seq,
            "over_limit_count": over_limit,
            "over_limit_ratio": round(over_limit / float(count), 4),
            "used_fallback_template": used_fallback,
        }
    )


def cmd_preview(args: argparse.Namespace) -> None:
    limit = max(1, min(int(args.limit), 50))
    tokenizer = load_tokenizer(args.model)
    has_chat_template = bool(
        hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None)
    )

    items: List[Dict[str, Any]] = []
    for line_no, row in iter_jsonl_rows(args.data_file):
        if len(items) >= limit:
            break
        try:
            fmt, rendered, tok_len, fallback, warning = render_row(tokenizer, row)
        except Exception as exc:
            raise ValueError(f"jsonl error at line {line_no}: {exc}") from exc
        item: Dict[str, Any] = {
            "index": len(items),
            "line": line_no,
            "format_type": fmt,
            "rendered": rendered,
            "token_count": tok_len,
            "used_fallback": fallback,
        }
        if warning:
            item["warning"] = warning
        items.append(item)

    emit_json({"has_chat_template": has_chat_template, "items": items})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tokenizer 统计与聊天模板预览脚本")
    sub = parser.add_subparsers(dest="command", required=True)

    p_stats = sub.add_parser("stats", help="统计 JSONL token 长度分布")
    p_stats.add_argument("--model", required=True, help="本地模型路径或 HF 仓库 ID")
    p_stats.add_argument("--data-file", required=True, help="JSONL 数据文件路径")
    p_stats.add_argument("--max-seq", type=int, default=2048, help="最大序列长度阈值")
    p_stats.set_defaults(func=cmd_stats)

    p_preview = sub.add_parser("preview", help="按 apply_chat_template 预览前 N 条")
    p_preview.add_argument("--model", required=True, help="本地模型路径或 HF 仓库 ID")
    p_preview.add_argument("--data-file", required=True, help="JSONL 数据文件路径")
    p_preview.add_argument("--limit", type=int, default=5, help="预览条数上限")
    p_preview.set_defaults(func=cmd_preview)

    return parser


def main() -> int:
    # 将第三方库 stdout 杂项输出统一导入 stderr，保证 stdout 仅含单个 JSON 对象
    sys.stdout = sys.stderr
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
        return 0
    except SystemExit:
        raise
    except Exception as exc:
        emit_json({"error": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
