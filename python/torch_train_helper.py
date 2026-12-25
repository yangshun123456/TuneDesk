#!/usr/bin/env python3
"""PyTorch/PEFT 显式微调训练脚本，支持 CUDA、ROCm、XPU、DirectML 与 CPU。

所有结构化事件以单行 JSON 写入 stdout（event: init|metric|saved|warning|done|error），
第三方库杂项打印统一重定向至 stderr。采用显式 PyTorch 训练循环以规避 DirectML 下
Trainer 默认 pin_memory / fused AdamW / AMP GradScaler 导致的兼容性崩溃。
"""

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_REAL_STDOUT = sys.stdout

SUPPORTED_PROVIDERS = ("cuda", "xpu", "rocm", "directml", "cpu")
SUPPORTED_MODES = ("lora", "dora", "qlora")

DEFAULT_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

_FALLBACK_TARGET_MODULE_GROUPS = [
    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
    ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    ["c_attn", "c_proj", "c_fc"],
    ["Wqkv", "out_proj", "w1", "w2", "w3"],
]

_DTYPE_ALIASES = {
    "auto": "auto",
    "fp32": "fp32",
    "float32": "fp32",
    "fp16": "fp16",
    "float16": "fp16",
    "bf16": "bf16",
    "bfloat16": "bf16",
}


def detect_bf16_support(torch_mod: Any, provider: str) -> bool:
    """统一探测当前 PyTorch 后端是否支持 bf16。"""
    prov = normalize_provider(provider)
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


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return num


def emit_event(event: str, **fields: Any) -> Dict[str, Any]:
    """向原始 stdout 输出单行结构化 JSON 事件并立即刷新。"""
    payload: Dict[str, Any] = {"event": event}
    if event == "metric":
        payload.update(
            {
                "split": str(fields.get("split", "train")),
                "step": int(fields.get("step", 0)),
                "loss": _safe_float(fields.get("loss", 0.0)),
                "lr": _safe_float(fields.get("lr", 0.0)),
                "it_per_sec": _safe_float(fields.get("it_per_sec", 0.0)),
                "tok_per_sec": _safe_float(fields.get("tok_per_sec", 0.0)),
                "peak_mem_gb": _safe_float(fields.get("peak_mem_gb", 0.0)),
            }
        )
    else:
        for k, v in fields.items():
            if isinstance(v, float) and not math.isfinite(v):
                payload[k] = 0.0
            else:
                payload[k] = v

    stream = _REAL_STDOUT if _REAL_STDOUT is not None else sys.stdout
    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()
    return payload


def normalize_provider(provider: str) -> str:
    return str(provider or "").strip().lower()


def normalize_mode(mode: str) -> str:
    return str(mode or "lora").strip().lower()


def resolve_dtype(provider: str, requested: str = "auto", bf16_supported: bool = True) -> str:
    """根据计算后端与硬件能力解析实际训练精度。"""
    prov = normalize_provider(provider)
    req_raw = str(requested or "auto").strip().lower()
    if req_raw not in _DTYPE_ALIASES:
        raise ValueError(f"不支持的精度类型：{requested}（可选 auto、fp32、fp16、bf16）。")
    req = _DTYPE_ALIASES[req_raw]

    if prov == "cpu":
        return "fp32"

    if prov == "directml":
        if req == "fp32":
            return "fp32"
        # DirectML 不支持 bf16，统一回退到 fp16（运行期若算子不支持将自动再降级 fp32）。
        return "fp16"

    if req == "auto":
        return "bf16" if bf16_supported else "fp16"

    if req == "bf16" and prov in ("cuda", "rocm", "xpu") and not bf16_supported:
        return "fp16"

    return req


def validate_provider_options(cfg: Dict[str, Any]) -> None:
    """校验 provider 与微调模式组合是否受支持，失败抛出中文错误信息。"""
    provider = normalize_provider(cfg.get("provider", ""))
    mode = normalize_mode(cfg.get("mode", "lora"))

    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"不支持的计算后端：{provider or '(空)'}（可选 {', '.join(SUPPORTED_PROVIDERS)}）。"
        )
    if mode not in SUPPORTED_MODES:
        raise ValueError(
            f"不支持的微调模式：{mode or '(空)'}（可选 {', '.join(SUPPORTED_MODES)}）。"
        )

    if provider == "directml" and mode in ("qlora", "dora"):
        raise ValueError(
            f"DirectML 后端不支持 {mode.upper()} 模式（不支持 bitsandbytes 与 DoRA），请改用 LoRA。"
        )
    if provider == "cpu" and mode in ("qlora", "dora"):
        raise ValueError(
            f"CPU 后端不支持 {mode.upper()} 模式，请改用 LoRA（FP32）。"
        )
    if provider in ("xpu", "rocm") and mode == "dora":
        raise ValueError(
            f"{provider.upper()} 后端当前不支持 DoRA 模式，请改用 LoRA。"
        )


def resolve_lora_target_modules(
    num_layers: int = 0,
    available_modules: Optional[Sequence[str]] = None,
) -> List[str]:
    """根据模型实际线性层名称选择 LoRA target_modules；无候选时返回常见默认列表。"""
    del num_layers  # 层数切片由 resolve_layers_to_transform 映射至 PEFT layers_to_transform。
    if not available_modules:
        return list(DEFAULT_LORA_TARGET_MODULES)

    avail_set = {str(name).strip() for name in available_modules if str(name).strip()}
    for group in _FALLBACK_TARGET_MODULE_GROUPS:
        matched = [m for m in group if m in avail_set]
        if matched:
            return matched

    return list(DEFAULT_LORA_TARGET_MODULES)


def resolve_layers_to_transform(num_layers: int, total_layers: Optional[int]) -> Optional[List[int]]:
    """将 MLX 语义的「最后 N 层微调」映射为 PEFT layers_to_transform 索引列表。"""
    n = int(num_layers or 0)
    if n <= 0 or total_layers is None or total_layers <= 0 or n >= total_layers:
        return None
    start = max(0, total_layers - n)
    return list(range(start, total_layers))


def _fallback_format_messages(messages: List[Dict[str, Any]], add_generation_prompt: bool = False) -> str:
    parts = [f"{str(m.get('role', ''))}: {str(m.get('content', ''))}" for m in messages]
    text = "\n".join(parts)
    if add_generation_prompt:
        text = (text + "\n" if text else "") + "assistant: "
    return text


def _has_chat_template(tokenizer: Any) -> bool:
    return bool(
        hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None)
    )


def _render_messages(
    tokenizer: Any,
    messages: List[Dict[str, Any]],
    add_generation_prompt: bool = False,
) -> Tuple[str, bool]:
    if _has_chat_template(tokenizer):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            if isinstance(rendered, str):
                return rendered, False
        except Exception as exc:
            sys.stderr.write(f"[torch_train_helper] apply_chat_template 失败，回退拼接: {exc}\n")
    return _fallback_format_messages(messages, add_generation_prompt=add_generation_prompt), True


def format_sample_for_sft(
    obj: Dict[str, Any],
    tokenizer: Any,
    max_seq_length: int = 2048,
    mask_prompt: bool = False,
) -> Dict[str, List[int]]:
    """将单条 JSONL 样本（messages / text / prompt+completion）转为 SFT 张量字段。"""
    if not isinstance(obj, dict):
        raise ValueError("样本必须为 JSON 对象。")
    max_len = max(1, int(max_seq_length))

    prompt_len = 0
    if "messages" in obj:
        messages = obj["messages"]
        if not isinstance(messages, list) or len(messages) == 0:
            raise ValueError("messages 字段必须为非空数组。")
        full_text, used_fallback = _render_messages(tokenizer, messages, add_generation_prompt=False)
        add_special = used_fallback
        input_ids = list(tokenizer.encode(full_text, add_special_tokens=add_special))

        if mask_prompt:
            last_assistant_idx = -1
            for i, msg in enumerate(messages):
                if isinstance(msg, dict) and str(msg.get("role", "")).strip().lower() == "assistant":
                    last_assistant_idx = i
            if last_assistant_idx > 0:
                prefix_text, prefix_fallback = _render_messages(
                    tokenizer,
                    messages[:last_assistant_idx],
                    add_generation_prompt=True,
                )
                prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=prefix_fallback)
                prompt_len = len(prefix_ids)

    elif "text" in obj:
        text = obj["text"]
        if not isinstance(text, str):
            raise ValueError("text 字段必须为字符串。")
        input_ids = list(tokenizer.encode(text, add_special_tokens=True))

    elif "prompt" in obj and "completion" in obj:
        prompt = obj["prompt"]
        completion = obj["completion"]
        if not isinstance(prompt, str) or not isinstance(completion, str):
            raise ValueError("prompt 与 completion 字段必须为字符串。")
        input_ids = list(tokenizer.encode(prompt + completion, add_special_tokens=True))
        if mask_prompt and prompt:
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
            prompt_len = len(prompt_ids)

    else:
        raise ValueError("缺少有效字段：需要 messages、text 或 prompt+completion。")

    labels = list(input_ids)
    if mask_prompt and prompt_len > 0:
        mask_end = min(prompt_len, len(labels))
        for i in range(mask_end):
            labels[i] = -100

    input_ids = input_ids[:max_len]
    labels = labels[:max_len]
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def load_jsonl_rows(data_file: str) -> List[Dict[str, Any]]:
    """按 UTF-8-SIG 读取 JSONL（兼容 Windows PowerShell 生成的 BOM），跳过空行。"""
    rows: List[Dict[str, Any]] = []
    with open(data_file, "r", encoding="utf-8-sig") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL 第 {line_no} 行格式错误: {exc.msg}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL 第 {line_no} 行必须为 JSON 对象。")
            rows.append(obj)
    return rows


def is_dml_dtype_error(exc: BaseException) -> bool:
    """判断异常是否属于 DirectML 不支持 FP16/Half 精度算子导致的运行期错误。"""
    msg = str(exc).lower()
    dtype_tokens = ("half", "float16", "fp16", "bfloat16", "bf16")
    op_tokens = ("not implemented", "unsupported", "doesn't support", "not supported", "dml", "directml")
    return any(dt in msg for dt in dtype_tokens) and any(ot in msg for ot in op_tokens)


def validate_resume_checkpoint(resume_path: str) -> None:
    """校验续训检查点目录及关键 PEFT 文件是否存在，无效时抛出中文 ValueError。"""
    path = str(resume_path or "").strip()
    if not path:
        return
    if not os.path.isdir(path):
        raise ValueError(f"续训检查点目录不存在：{path}")
    cfg_path = os.path.join(path, "adapter_config.json")
    has_weights = os.path.isfile(os.path.join(path, "adapter_model.safetensors")) or os.path.isfile(
        os.path.join(path, "adapter_model.bin")
    )
    if not os.path.isfile(cfg_path) or not has_weights:
        raise ValueError(
            f"续训检查点缺少必要文件（需要 adapter_config.json 与 adapter_model.safetensors/bin）：{path}"
        )


def resolve_resume_plan(resume_path: str, raw_iters: Any) -> Tuple[int, int]:
    """解析续训步数计划：遵循 fork-resume 语义，校验检查点有效后在新 adapter_dir 上执行 1..iters 步。"""
    validate_resume_checkpoint(resume_path)
    if raw_iters is None:
        iters = 100
    else:
        try:
            iters = int(raw_iters)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"iters 必须为大于 0 的整数：{raw_iters}") from exc
    if iters <= 0:
        raise ValueError(f"iters 必须为大于 0 的整数，当前值：{iters}")
    return 0, iters


def _collect_linear_module_names(model: Any) -> List[str]:
    names: List[str] = []
    seen = set()
    for full_name, module in model.named_modules():
        if not full_name:
            continue
        cls_name = type(module).__name__
        if "Linear" in cls_name or "Conv1D" in cls_name:
            short = full_name.split(".")[-1]
            if short not in seen:
                seen.add(short)
                names.append(short)
    return names


def _detect_num_hidden_layers(model: Any) -> Optional[int]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    for attr in ("num_hidden_layers", "n_layer", "num_layers"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    return None


def _torch_dtype_from_key(torch_mod: Any, key: str) -> Any:
    if key == "bf16":
        return torch_mod.bfloat16
    if key == "fp16":
        return torch_mod.float16
    return torch_mod.float32


def _resolve_device(torch_mod: Any, provider: str, gpu_index: int) -> Any:
    idx = max(0, int(gpu_index or 0))
    if provider in ("cuda", "rocm"):
        return torch_mod.device(f"cuda:{idx}")
    if provider == "xpu":
        return torch_mod.device(f"xpu:{idx}")
    if provider == "directml":
        import torch_directml  # type: ignore

        return torch_directml.device(idx)
    return torch_mod.device("cpu")


def _peak_mem_gb(torch_mod: Any, provider: str, device: Any) -> float:
    try:
        if provider in ("cuda", "rocm") and torch_mod.cuda.is_available():
            return float(torch_mod.cuda.max_memory_allocated(device)) / float(1024 ** 3)
        if provider == "xpu" and hasattr(torch_mod, "xpu") and torch_mod.xpu.is_available():
            return float(torch_mod.xpu.max_memory_allocated(device)) / float(1024 ** 3)
    except Exception:
        return 0.0
    return 0.0


def _compute_lr(step: int, total_steps: int, base_lr: float) -> float:
    if total_steps <= 1:
        return base_lr
    warmup_steps = min(10, max(1, total_steps // 20))
    if step <= warmup_steps:
        return base_lr * float(step) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = base_lr * 0.1
    return min_lr + (base_lr - min_lr) * cosine


def _collate_batch(
    samples: List[Dict[str, List[int]]],
    pad_token_id: int,
    torch_mod: Any,
    device: Any,
) -> Tuple[Any, Any, Any, int]:
    max_len = max(len(s["input_ids"]) for s in samples)
    input_ids_rows: List[List[int]] = []
    mask_rows: List[List[int]] = []
    label_rows: List[List[int]] = []
    total_tokens = 0

    for s in samples:
        ids = s["input_ids"]
        mask = s["attention_mask"]
        labels = s["labels"]
        pad_n = max_len - len(ids)
        input_ids_rows.append(ids + [pad_token_id] * pad_n)
        mask_rows.append(mask + [0] * pad_n)
        label_rows.append(labels + [-100] * pad_n)
        total_tokens += len(ids)

    input_ids_t = torch_mod.tensor(input_ids_rows, dtype=torch_mod.long, device=device)
    mask_t = torch_mod.tensor(mask_rows, dtype=torch_mod.long, device=device)
    labels_t = torch_mod.tensor(label_rows, dtype=torch_mod.long, device=device)
    return input_ids_t, mask_t, labels_t, total_tokens


def _save_adapter_checkpoint(peft_model: Any, adapter_dir: str, step: int) -> str:
    ckpt_dir = os.path.join(adapter_dir, "checkpoints", f"step-{step}")
    os.makedirs(ckpt_dir, exist_ok=True)
    peft_model.save_pretrained(ckpt_dir, safe_serialization=True)
    emit_event("saved", step=step, path=ckpt_dir)
    return ckpt_dir


def _sync_final_adapter(ckpt_dir: str, adapter_dir: str) -> None:
    os.makedirs(adapter_dir, exist_ok=True)
    for name in os.listdir(ckpt_dir):
        src = os.path.join(ckpt_dir, name)
        dst = os.path.join(adapter_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, dst)


def _load_and_tokenize(
    data_file: str,
    tokenizer: Any,
    max_seq_length: int,
    mask_prompt: bool,
) -> List[Dict[str, List[int]]]:
    raw_rows = load_jsonl_rows(data_file)
    samples: List[Dict[str, List[int]]] = []
    skipped = 0
    for line_idx, obj in enumerate(raw_rows, start=1):
        try:
            sample = format_sample_for_sft(
                obj,
                tokenizer,
                max_seq_length=max_seq_length,
                mask_prompt=mask_prompt,
            )
        except Exception as exc:
            raise ValueError(f"{os.path.basename(data_file)} 第 {line_idx} 条样本无效: {exc}") from exc
        if len(sample["input_ids"]) < 2 or not any(v != -100 for v in sample["labels"]):
            skipped += 1
            continue
        samples.append(sample)
    if skipped > 0:
        sys.stderr.write(
            f"[torch_train_helper] {os.path.basename(data_file)} 跳过 {skipped} 条无效/全掩码样本。\n"
        )
    return samples


def _build_optimizer(torch_mod: Any, model: Any, lr: float, provider: str) -> Any:
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("没有可训练参数，请检查 LoRA target_modules 与模型结构。")
    # 统一使用标准 AdamW（关闭 fused/foreach），避免 DirectML 与部分驱动报错。
    if provider == "directml":
        return torch_mod.optim.AdamW(trainable, lr=lr, fused=False, foreach=False)
    return torch_mod.optim.AdamW(trainable, lr=lr)


def _enable_grad_checkpointing(model: Any) -> None:
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def _evaluate_validation(
    model: Any,
    val_samples: List[Dict[str, List[int]]],
    batch_size: int,
    val_batches: int,
    pad_token_id: int,
    torch_mod: Any,
    device: Any,
) -> float:
    if not val_samples or val_batches == 0:
        return 0.0
    total_batches = math.ceil(len(val_samples) / float(batch_size))
    limit = total_batches if val_batches < 0 else min(total_batches, val_batches)
    if limit <= 0:
        return 0.0

    was_training = model.training
    model.eval()
    total_loss = 0.0
    done = 0
    try:
        with torch_mod.no_grad():
            for b in range(limit):
                chunk = val_samples[b * batch_size : (b + 1) * batch_size]
                if not chunk:
                    break
                input_ids, attn_mask, labels, _ = _collate_batch(chunk, pad_token_id, torch_mod, device)
                outputs = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                total_loss += float(outputs.loss.detach().float().cpu().item())
                done += 1
    finally:
        if was_training:
            model.train()

    return (total_loss / float(done)) if done > 0 else 0.0


def extract_runtime_int_options(cfg: Dict[str, Any]) -> Dict[str, int]:
    """提取整型运行参数：保留显式 0（val_batches/seed）并将 gpu_index 钳位至非负值。"""
    raw_gpu = cfg.get("gpu_index")
    raw_val_batches = cfg.get("val_batches")
    raw_seed = cfg.get("seed")
    return {
        "gpu_index": max(0, int(0 if raw_gpu is None else raw_gpu)),
        "val_batches": int(10 if raw_val_batches is None else raw_val_batches),
        "seed": int(42 if raw_seed is None else raw_seed),
    }


def run_training(cfg: Dict[str, Any]) -> None:
    validate_provider_options(cfg)

    provider = normalize_provider(cfg.get("provider", "cpu"))
    mode = normalize_mode(cfg.get("mode", "lora"))
    model_path = os.path.expanduser(str(cfg.get("model_path", "")).strip())
    data_dir = os.path.expanduser(str(cfg.get("data_dir", "")).strip())
    adapter_dir = os.path.expanduser(str(cfg.get("adapter_dir", "")).strip())
    int_opts = extract_runtime_int_options(cfg)
    gpu_index = int_opts["gpu_index"]
    requested_dtype = str(cfg.get("dtype", "auto") or "auto").strip().lower()

    raw_iters = cfg["iters"] if "iters" in cfg else 100
    resume_path = os.path.expanduser(str(cfg.get("resume_from_checkpoint", "") or "").strip())
    start_step, end_step = resolve_resume_plan(resume_path, raw_iters)
    iters = end_step
    batch_size = max(1, int(cfg.get("batch_size", 1) or 1))
    learning_rate = float(cfg.get("learning_rate", 2e-5) or 2e-5)
    max_seq_length = max(1, int(cfg.get("max_seq_length", 2048) or 2048))
    num_layers = int(cfg.get("num_layers", 0) or 0)
    lora_rank = max(1, int(cfg.get("lora_rank", 8) or 8))
    # 本项目的 lora_scale 与 PEFT lora_alpha 语义一致（如 rank=8 对应 lora_scale=16）。
    lora_alpha = max(1, int(round(float(cfg.get("lora_scale", lora_rank * 2) or (lora_rank * 2)))))
    lora_dropout = max(0.0, float(cfg.get("lora_dropout", 0.0) or 0.0))
    grad_checkpoint = bool(cfg.get("grad_checkpoint", False)) or provider == "directml"
    mask_prompt = bool(cfg.get("mask_prompt", False))
    steps_per_report = max(1, int(cfg.get("steps_per_report", 10) or 10))
    steps_per_eval = int(cfg.get("steps_per_eval", 0) or 0)
    save_every = max(1, int(cfg.get("save_every", iters) or iters))
    val_batches = int_opts["val_batches"]
    seed = int_opts["seed"]

    if not model_path:
        raise ValueError("缺少 model_path 配置。")
    if not data_dir:
        raise ValueError("缺少 data_dir 配置。")
    if not adapter_dir:
        raise ValueError("缺少 adapter_dir 配置。")

    train_file = os.path.join(data_dir, "train.jsonl")
    valid_file = os.path.join(data_dir, "valid.jsonl")
    if not os.path.isfile(train_file):
        raise ValueError(f"未找到训练集文件：{train_file}")

    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"缺少 PyTorch 微调依赖（torch/transformers/peft）：{exc}，请先在「环境设置」中安装或修复运行时环境。"
        ) from exc

    random.seed(seed)
    torch.manual_seed(seed)
    if provider in ("cuda", "rocm") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    bf16_supported = detect_bf16_support(torch, provider)

    active_dtype = resolve_dtype(provider, requested_dtype, bf16_supported=bf16_supported)
    if provider == "directml" and requested_dtype in ("bf16", "bfloat16"):
        emit_event(
            "warning",
            code="dml_bf16_downgrade",
            message="DirectML 不支持 bf16，已自动切换为 fp16。",
        )
    torch_dtype = _torch_dtype_from_key(torch, active_dtype)
    device = _resolve_device(torch, provider, gpu_index)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.pad_token_id = 0
    pad_token_id = int(tokenizer.pad_token_id)

    train_samples = _load_and_tokenize(train_file, tokenizer, max_seq_length, mask_prompt)
    if not train_samples:
        raise ValueError("训练集为空或所有样本在截断/掩码后无效。")
    val_samples: List[Dict[str, List[int]]] = []
    if os.path.isfile(valid_file) and steps_per_eval > 0:
        val_samples = _load_and_tokenize(valid_file, tokenizer, max_seq_length, mask_prompt)

    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
    }
    if mode == "qlora":
        try:
            from transformers import BitsAndBytesConfig  # type: ignore
        except ImportError as exc:
            raise RuntimeError("当前 transformers 版本不支持 BitsAndBytesConfig，无法运行 QLoRA。") from exc
        if provider not in ("cuda", "xpu", "rocm"):
            raise ValueError(f"{provider.upper()} 后端不支持 QLoRA。")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
        load_kwargs["quantization_config"] = bnb_config
        load_kwargs["device_map"] = {"": gpu_index if provider in ("cuda", "rocm") else device}
    else:
        load_kwargs["torch_dtype"] = torch_dtype

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    if mode == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_checkpoint)
    else:
        model = model.to(device)
        if grad_checkpoint:
            _enable_grad_checkpointing(model)

    if resume_path:
        # 从父检查点初始化权重，并在新 adapter_dir 中执行完整的 1..iters 步（fork-resume 语义）。
        model = PeftModel.from_pretrained(model, resume_path, is_trainable=True)
    else:
        linear_names = _collect_linear_module_names(model)
        target_modules = resolve_lora_target_modules(num_layers, available_modules=linear_names)
        total_layers = _detect_num_hidden_layers(model)
        layers_to_transform = resolve_layers_to_transform(num_layers, total_layers)
        peft_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
            layers_to_transform=layers_to_transform,
            use_dora=(mode == "dora"),
        )
        model = get_peft_model(model, peft_cfg)

    if grad_checkpoint:
        _enable_grad_checkpointing(model)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emit_event(
        "init",
        provider=provider,
        device=str(device),
        dtype=active_dtype,
        trainable_params=int(trainable_params),
    )

    optimizer = _build_optimizer(torch, model, learning_rate, provider)
    os.makedirs(adapter_dir, exist_ok=True)

    model.train()
    if provider in ("cuda", "rocm") and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except Exception:
            pass

    rng = random.Random(seed)
    order = list(range(len(train_samples)))
    rng.shuffle(order)
    cursor = 0

    def _next_batch() -> List[Dict[str, List[int]]]:
        nonlocal cursor, order
        batch: List[Dict[str, List[int]]] = []
        for _ in range(batch_size):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            batch.append(train_samples[order[cursor]])
            cursor += 1
        return batch

    t_window = time.perf_counter()
    window_steps = 0
    window_tokens = 0
    window_loss = 0.0
    best_val_loss: Optional[float] = None
    last_ckpt_dir = ""
    last_saved_step = -1
    final_step = start_step

    for step in range(start_step + 1, end_step + 1):
        final_step = step
        cur_lr = _compute_lr(step, iters, learning_rate)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        batch = _next_batch()
        input_ids, attn_mask, labels, batch_tokens = _collate_batch(batch, pad_token_id, torch, device)

        optimizer.zero_grad(set_to_none=True)
        try:
            outputs = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
        except RuntimeError as exc:
            if provider == "directml" and active_dtype == "fp16" and is_dml_dtype_error(exc):
                emit_event(
                    "warning",
                    code="dml_fp16_fallback",
                    message="DirectML 不支持当前模型的 fp16 算子，已自动回退到 fp32 重试。",
                )
                active_dtype = "fp32"
                model = model.to(dtype=torch.float32)
                optimizer = _build_optimizer(torch, model, cur_lr, provider)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = outputs.loss
                loss.backward()
            else:
                raise

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
        optimizer.step()

        loss_val = float(loss.detach().float().cpu().item())
        if not math.isfinite(loss_val):
            raise RuntimeError(f"第 {step} 步出现异常 Loss（{loss_val}），已终止训练以防权重损坏。")

        window_loss += loss_val
        window_steps += 1
        window_tokens += batch_tokens

        should_report = step == start_step + 1 or (step % steps_per_report == 0) or step == end_step
        if should_report:
            elapsed = max(1e-6, time.perf_counter() - t_window)
            emit_event(
                "metric",
                split="train",
                step=step,
                loss=round(window_loss / float(window_steps), 6),
                lr=cur_lr,
                it_per_sec=round(float(window_steps) / elapsed, 4),
                tok_per_sec=round(float(window_tokens) / elapsed, 2),
                peak_mem_gb=round(_peak_mem_gb(torch, provider, device), 3),
            )
            t_window = time.perf_counter()
            window_steps = 0
            window_tokens = 0
            window_loss = 0.0

        if steps_per_eval > 0 and val_samples and ((step % steps_per_eval == 0) or step == end_step):
            t_val = time.perf_counter()
            val_loss = _evaluate_validation(
                model,
                val_samples,
                batch_size,
                val_batches,
                pad_token_id,
                torch,
                device,
            )
            val_elapsed = max(1e-6, time.perf_counter() - t_val)
            if best_val_loss is None or val_loss < best_val_loss:
                best_val_loss = val_loss
            emit_event(
                "metric",
                split="val",
                step=step,
                loss=round(val_loss, 6),
                lr=cur_lr,
                it_per_sec=round(1.0 / val_elapsed, 4),
                tok_per_sec=0.0,
                peak_mem_gb=round(_peak_mem_gb(torch, provider, device), 3),
            )

        if step % save_every == 0:
            last_ckpt_dir = _save_adapter_checkpoint(model, adapter_dir, step)
            last_saved_step = step

    if last_saved_step != final_step:
        last_ckpt_dir = _save_adapter_checkpoint(model, adapter_dir, final_step)

    if last_ckpt_dir:
        _sync_final_adapter(last_ckpt_dir, adapter_dir)

    emit_event(
        "done",
        final_step=final_step,
        best_val_loss=round(best_val_loss, 6) if best_val_loss is not None else 0.0,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PyTorch/PEFT 显式微调训练脚本")
    parser.add_argument("--config", required=True, help="训练配置 JSON 文件路径")
    return parser


def main() -> int:
    # 将第三方库 stdout 杂项输出统一重定向至 stderr，保证 stdout 仅输出结构化 JSON 行。
    sys.stdout = sys.stderr
    parser = build_parser()
    args = parser.parse_args()
    try:
        with open(os.path.expanduser(args.config), "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict):
            raise ValueError("训练配置文件根节点必须为 JSON 对象。")
        run_training(cfg)
        return 0
    except KeyboardInterrupt:
        emit_event("error", code="interrupted", message="训练任务已取消。")
        return 130
    except SystemExit:
        raise
    except Exception as exc:
        emit_event("error", code=type(exc).__name__, message=str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
