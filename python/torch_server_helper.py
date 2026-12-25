#!/usr/bin/env python3
"""轻量 OpenAI 兼容本地推理服务（基于标准库 ThreadingHTTPServer + PyTorch/Transformers）。

提供端点：
- GET  /health
- GET  /v1/models
- POST /v1/chat/completions（支持 stream: true SSE 逐 token 流式与非流式 JSON）
"""

import argparse
import base64
import binascii
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
import signal
import sys
import tempfile
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SSE_DONE = "data: [DONE]\n\n"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024
_ALLOWED_IMAGE_MIMES = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
}
_VLM_MODEL_TYPES = {
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3_vl",
    "llava",
    "llava_next",
    "llava_onevision",
    "gemma3",
    "gemma3n",
    "internvl",
    "minicpmv",
    "pixtral",
    "mllama",
    "paligemma",
    "idefics",
    "idefics2",
    "idefics3",
    "phi3_v",
    "phi4mm",
    "smolvlm",
    "molmo",
    "florence2",
    "janus",
    "deepseek_vl",
    "vision_encoder_decoder",
    "aria",
    "aya_vision",
    "mistral3",
    "kimi_vl",
}
_VLM_ARCH_TOKENS = (
    "vlfor",
    "vision2seq",
    "imagetexttotext",
    "llava",
    "mllama",
    "paligemma",
    "internvl",
    "pixtral",
    "idefics",
    "gemma3forconditionalgeneration",
    "qwen2vl",
    "qwen2_5_vl",
    "qwen3vl",
    "smolvlm",
    "minicpmv",
    "phi3v",
    "molmo",
    "florence2",
    "janus",
    "deepseekvl",
)


def is_vlm_model_dir(model_path: str) -> bool:
    """仅依据模型目录内 config.json 判断是否为原生多模态识图（VLM）模型。"""
    if not model_path:
        return False
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    except Exception:
        return False
    if not isinstance(cfg, dict):
        return False
    model_type = str(cfg.get("model_type") or "").strip().lower()
    if model_type in _VLM_MODEL_TYPES or model_type.endswith("_vl"):
        return True
    archs = cfg.get("architectures")
    if isinstance(archs, list):
        for arch in archs:
            low = str(arch or "").strip().lower()
            if any(tok in low for tok in _VLM_ARCH_TOKENS):
                return True
    return False


def decode_image_data_url(data_url: str) -> Tuple[bytes, str]:
    """校验并解码 base64 图片 data URL，返回 (bytes, 扩展名)。"""
    raw_url = (data_url or "").strip()
    if not raw_url.startswith("data:") or ";base64," not in raw_url:
        raise ValueError("图片地址必须为合法的 data:image/*;base64,... 格式。")
    header, b64_part = raw_url.split(";base64,", 1)
    mime = header[len("data:") :].strip().lower()
    ext = _ALLOWED_IMAGE_MIMES.get(mime)
    if not ext:
        raise ValueError(f"不支持的图片 MIME 类型 {mime!r}：仅支持 PNG / JPEG / WebP。")
    try:
        data = base64.b64decode(b64_part, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"图片 base64 编码无效：{exc}") from exc
    if not data:
        raise ValueError("图片数据为空。")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("单张图片大小超过 10 MiB 上限。")
    return data, ext


def parse_multimodal_messages(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """校验并规整 OpenAI 多模态 messages，返回 (normalized_messages, image_data_urls)。"""
    normalized: List[Dict[str, Any]] = []
    image_urls: List[str] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"messages[{idx}] 必须为 JSON 对象。")
        role = str(msg.get("role") or "user")
        content = msg.get("content", "")
        if isinstance(content, str):
            normalized.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise ValueError(f"messages[{idx}].content 必须为字符串或内容块数组。")
        parts: List[Dict[str, Any]] = []
        for pidx, part in enumerate(content):
            if not isinstance(part, dict):
                raise ValueError(f"messages[{idx}].content[{pidx}] 必须为对象。")
            ptype = str(part.get("type") or "").strip()
            if ptype == "text":
                parts.append({"type": "text", "text": str(part.get("text") or "")})
            elif ptype == "image_url":
                img_obj = part.get("image_url")
                url = img_obj.get("url") if isinstance(img_obj, dict) else ""
                if not isinstance(url, str) or not url.strip():
                    raise ValueError(f"messages[{idx}].content[{pidx}].image_url.url 缺失。")
                # 触发严格 base64 / MIME / 10 MiB 校验
                decode_image_data_url(url)
                image_urls.append(url.strip())
                parts.append({"type": "image"})
            else:
                raise ValueError(f"不支持的内容块类型：{ptype!r}")
        normalized.append({"role": role, "content": parts})
    return normalized, image_urls


def materialize_data_urls_to_tempfiles(data_urls: Sequence[str], temp_dir: Optional[str] = None) -> List[str]:
    """将 base64 图片 data URL 写入临时文件，若中途失败则立即清理已创建文件。"""
    paths: List[str] = []
    try:
        for url in data_urls:
            raw, ext = decode_image_data_url(url)
            fd, path = tempfile.mkstemp(prefix="tunedesk-vlm-", suffix=ext, dir=temp_dir)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(raw)
            except Exception:
                try:
                    os.unlink(path)
                except OSError:
                    pass
                raise
            paths.append(path)
        return paths
    except Exception:
        cleanup_temp_files(paths)
        raise


def cleanup_temp_files(paths: Sequence[str]) -> None:
    """安全删除临时图片文件集合。"""
    for p in paths:
        if not p:
            continue
        try:
            if os.path.exists(p):
                os.unlink(p)
        except OSError:
            pass


def build_chat_prompt(tokenizer: Any, messages: List[Dict[str, Any]]) -> str:
    """优先使用 tokenizer（或 AutoProcessor.tokenizer）的 apply_chat_template 构造提示词，失败时回退简单拼接。"""
    nested_tok = getattr(tokenizer, "tokenizer", None)
    has_template = bool(
        hasattr(tokenizer, "apply_chat_template")
        and (getattr(tokenizer, "chat_template", None) or getattr(nested_tok, "chat_template", None))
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
            sys.stderr.write(f"[torch_server_helper] apply_chat_template 失败，已回退拼接: {exc}\n")

    lines = [f"{str(m.get('role', 'user'))}: {str(m.get('content', ''))}" for m in messages]
    lines.append("assistant: ")
    return "\n".join(lines)


def apply_stop_strings(text: str, stop_strings: Sequence[str]) -> Tuple[str, bool]:
    """若文本命中任意 stop 字符串，则在最早命中位置截断并返回 (文本, True)。"""
    earliest = -1
    for stop in stop_strings:
        if not stop:
            continue
        idx = text.find(stop)
        if idx >= 0 and (earliest < 0 or idx < earliest):
            earliest = idx
    if earliest >= 0:
        return text[:earliest], True
    return text, False


def _normalize_stop(raw_stop: Any) -> List[str]:
    if isinstance(raw_stop, str) and raw_stop:
        return [raw_stop]
    if isinstance(raw_stop, list):
        return [str(item) for item in raw_stop if isinstance(item, str) and item]
    return []


def format_models_response(model_id: str, created: Optional[int] = None) -> Dict[str, Any]:
    ts = int(time.time()) if created is None else int(created)
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": ts,
                "owned_by": "local",
            }
        ],
    }


def format_sse_chunk(
    completion_id: str,
    model_id: str,
    created: int,
    content: Optional[str] = None,
    role: Optional[str] = None,
    finish_reason: Optional[str] = None,
) -> str:
    """格式化 OpenAI Chat Completions 流式 SSE 数据块。"""
    delta: Dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(created),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def format_completion_response(
    completion_id: str,
    model_id: str,
    created: int,
    content: str,
    prompt_tokens: int,
    completion_tokens: int,
    finish_reason: str = "stop",
) -> Dict[str, Any]:
    """格式化非流式 OpenAI Chat Completions JSON 响应。"""
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(created),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens) + int(completion_tokens),
        },
    }


def validate_chat_messages(messages: Any) -> Optional[str]:
    """校验 /v1/chat/completions 的 messages 数组（含多模态图片 base64 与体积上限）。"""
    if not isinstance(messages, list) or len(messages) == 0:
        return "messages 必须为非空数组。"
    try:
        parse_multimodal_messages(messages)
    except ValueError as exc:
        return str(exc)
    return None


class CancelEventStoppingCriteria:
    """基于 threading.Event 的停止条件（纯标准库，便于零依赖单元测试）。"""

    def __init__(self, stop_event: threading.Event):
        self.stop_event = stop_event

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
        del input_ids, scores, kwargs
        return self.stop_event.is_set()


def build_hf_stopping_criteria(
    stop_event: threading.Event,
    stopping_criteria_base: Any,
    stopping_criteria_list_cls: Any,
) -> Any:
    """构造可传入 transformers model.generate 的 StoppingCriteriaList 实例。"""
    delegate = CancelEventStoppingCriteria(stop_event)

    class _EventCriteria(stopping_criteria_base):  # type: ignore[misc,valid-type]
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            return delegate(input_ids, scores, **kwargs)

    return stopping_criteria_list_cls([_EventCriteria()])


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
    """根据统一 bf16 探测结果返回推理 dtype。"""
    prov = (provider or "cpu").strip().lower()
    if prov == "cpu":
        return torch_mod.float32
    if prov == "directml":
        return torch_mod.float16
    return torch_mod.bfloat16 if detect_bf16_support(torch_mod, prov) else torch_mod.float16


def is_dml_dtype_error(exc: BaseException) -> bool:
    """判断异常是否属于 DirectML 不支持 FP16/Half 精度算子导致的运行期错误。"""
    msg = str(exc).lower()
    dtype_tokens = ("half", "float16", "fp16", "bfloat16", "bf16")
    op_tokens = ("not implemented", "unsupported", "doesn't support", "not supported", "dml", "directml")
    return any(dt in msg for dt in dtype_tokens) and any(ot in msg for ot in op_tokens)


def _try_dml_fp32_fallback(state: Any, exc: BaseException) -> bool:
    """在 DirectML + FP16 遇到算子不支持时，将模型回退至 FP32 并记录告警（仅触发一次）。"""
    if (
        getattr(state, "provider", "") == "directml"
        and getattr(state, "dtype", None) == state.torch.float16
        and is_dml_dtype_error(exc)
    ):
        sys.stderr.write(
            f"[torch_server_helper] DirectML FP16 算子不受支持，已自动回退 FP32 并重试一次: {exc}\n"
        )
        sys.stderr.flush()
        state.model = state.model.to(dtype=state.torch.float32)
        state.dtype = state.torch.float32
        return True
    return False


def _resolve_device(torch_mod: Any, provider: str, gpu_index: int) -> Tuple[Any, str]:
    prov = (provider or "cpu").strip().lower()
    idx = max(0, int(gpu_index or 0))
    if prov in ("cuda", "rocm"):
        return torch_mod.device(f"cuda:{idx}"), prov
    if prov == "xpu":
        return torch_mod.device(f"xpu:{idx}"), "xpu"
    if prov == "directml":
        import torch_directml  # type: ignore

        return torch_directml.device(idx), "directml"
    return torch_mod.device("cpu"), "cpu"


class _TorchModelState:
    def __init__(self, model_path: str, adapter_path: str, provider: str, gpu_index: int, model_id: str):
        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        self.torch = torch
        self.TextIteratorStreamer = TextIteratorStreamer
        self.StoppingCriteria = StoppingCriteria
        self.StoppingCriteriaList = StoppingCriteriaList
        self.model_id = model_id
        self.lock = threading.Lock()

        self.device, self.provider = _resolve_device(torch, provider, gpu_index)
        self.dtype = resolve_torch_dtype(torch, self.provider)
        self.is_vlm = is_vlm_model_dir(model_path)
        self.processor = None

        if self.is_vlm:
            from transformers import AutoProcessor  # type: ignore

            try:
                from transformers import AutoModelForImageTextToText as _VLMAutoModel  # type: ignore
            except ImportError:
                from transformers import AutoModelForVision2Seq as _VLMAutoModel  # type: ignore

            self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=False)
            self.tokenizer = getattr(self.processor, "tokenizer", None) or AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=False
            )
            if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            model = _VLMAutoModel.from_pretrained(
                model_path,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=False,
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
            if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=False,
            )
        if adapter_path:
            from peft import PeftModel  # type: ignore

            model = PeftModel.from_pretrained(model, adapter_path)

        self.model = model.to(self.device)
        self.model.eval()
        self.created = int(time.time())

    def prepare_inputs(self, messages: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], int]:
        norm_messages, image_urls = parse_multimodal_messages(messages)
        if self.is_vlm and image_urls and self.processor is not None:
            from PIL import Image  # type: ignore

            pil_images = []
            for url in image_urls:
                raw, _ext = decode_image_data_url(url)
                pil_images.append(Image.open(BytesIO(raw)).convert("RGB"))
            prompt = build_chat_prompt(self.processor, norm_messages)
            encoded = self.processor(text=[prompt], images=pil_images, return_tensors="pt")
            payload: Dict[str, Any] = {}
            for key, val in encoded.items():
                if hasattr(val, "to"):
                    if hasattr(val, "is_floating_point") and val.is_floating_point():
                        payload[key] = val.to(device=self.device, dtype=self.dtype)
                    else:
                        payload[key] = val.to(self.device)
                else:
                    payload[key] = val
            prompt_len = int(payload["input_ids"].shape[1]) if "input_ids" in payload else 0
            return payload, prompt_len

        prompt = build_chat_prompt(self.tokenizer, messages)
        encoded = self.tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        payload = {"input_ids": input_ids}
        if "attention_mask" in encoded:
            payload["attention_mask"] = encoded["attention_mask"].to(self.device)
        return payload, int(input_ids.shape[1])

    def build_gen_kwargs(self, req: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        max_tokens = req.get("max_tokens", 512)
        try:
            max_tokens = max(1, int(max_tokens))
        except (TypeError, ValueError):
            max_tokens = 512

        temperature = req.get("temperature", 0.7)
        try:
            temperature = max(0.0, float(temperature))
        except (TypeError, ValueError):
            temperature = 0.7

        kwargs: Dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            kwargs["temperature"] = temperature
            top_p = req.get("top_p")
            if top_p is not None:
                try:
                    top_p_val = float(top_p)
                    if 0.0 < top_p_val <= 1.0:
                        kwargs["top_p"] = top_p_val
                except (TypeError, ValueError):
                    pass

        if self.tokenizer.pad_token_id is not None:
            kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        if extra:
            kwargs.update(extra)
        return kwargs


def _make_handler(state: _TorchModelState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[torch_server_helper] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, status: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _send_error(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
            self._send_json(status, {"error": {"message": message, "type": err_type}})

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if path == "/v1/models":
                self._send_json(200, format_models_response(state.model_id, created=state.created))
                return
            self._send_error(404, f"未知路径：{path}", err_type="not_found_error")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_error(404, f"未知路径：{path}", err_type="not_found_error")
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_error(400, "Content-Length 请求头无效。")
                return
            if content_len < 0 or content_len > MAX_REQUEST_BODY_BYTES:
                self._send_error(413, "请求体大小超出上限（64 MiB）。")
                return
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_error(400, "请求体不是有效的 JSON。")
                return
            if not isinstance(req, dict):
                self._send_error(400, "请求体必须为 JSON 对象。")
                return

            messages = req.get("messages")
            msg_err = validate_chat_messages(messages)
            if msg_err:
                self._send_error(400, msg_err)
                return

            try:
                _norm_msgs, img_urls = parse_multimodal_messages(messages)
            except ValueError as exc:
                self._send_error(400, str(exc))
                return
            if img_urls and not getattr(state, "is_vlm", False):
                self._send_error(400, "当前加载的是纯文本模型，不支持 image_url 多模态输入。")
                return

            stream = bool(req.get("stream", False))
            stop_strings = _normalize_stop(req.get("stop"))
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            model_id = str(req.get("model") or state.model_id)

            try:
                if stream:
                    self._handle_stream(req, messages, stop_strings, completion_id, model_id, created)
                else:
                    self._handle_sync(req, messages, stop_strings, completion_id, model_id, created)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                sys.stderr.write(f"[torch_server_helper] 推理失败: {type(exc).__name__}: {exc}\n")
                if not stream:
                    self._send_error(500, f"{type(exc).__name__}: {exc}", err_type="server_error")

        def _handle_sync(
            self,
            req: Dict[str, Any],
            messages: List[Dict[str, Any]],
            stop_strings: List[str],
            completion_id: str,
            model_id: str,
            created: int,
        ) -> None:
            def _run_once() -> Tuple[int, int, str]:
                inputs, prompt_len = state.prepare_inputs(messages)
                gen_kwargs = state.build_gen_kwargs(req, inputs)
                with state.torch.inference_mode():
                    output_ids = state.model.generate(**gen_kwargs)
                generated_ids = output_ids[0][prompt_len:]
                completion_tokens = int(generated_ids.shape[0])
                text = state.tokenizer.decode(generated_ids, skip_special_tokens=True)
                return prompt_len, completion_tokens, text

            with state.lock:
                try:
                    prompt_len, completion_tokens, text = _run_once()
                except Exception as exc:
                    if not _try_dml_fp32_fallback(state, exc):
                        raise
                    prompt_len, completion_tokens, text = _run_once()

            text, _ = apply_stop_strings(text, stop_strings)
            self._send_json(
                200,
                format_completion_response(
                    completion_id,
                    model_id,
                    created,
                    text,
                    prompt_tokens=prompt_len,
                    completion_tokens=completion_tokens,
                    finish_reason="stop",
                ),
            )

        def _handle_stream(
            self,
            req: Dict[str, Any],
            messages: List[Dict[str, Any]],
            stop_strings: List[str],
            completion_id: str,
            model_id: str,
            created: int,
        ) -> None:
            def _write_sse(chunk: str) -> None:
                self.wfile.write(chunk.encode("utf-8"))
                self.wfile.flush()

            def _send_sse_headers() -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                _write_sse(format_sse_chunk(completion_id, model_id, created, role="assistant"))

            gen_error: List[BaseException] = []
            stop_event = threading.Event()
            headers_sent = False
            retried_fp32 = False
            thread: Optional[threading.Thread] = None

            def _prepare_attempt() -> Tuple[Any, Dict[str, Any], threading.Event]:
                attempt_stop = threading.Event()
                inputs, _ = state.prepare_inputs(messages)
                streamer = state.TextIteratorStreamer(
                    state.tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True,
                )
                stopping_criteria = build_hf_stopping_criteria(
                    attempt_stop,
                    state.StoppingCriteria,
                    state.StoppingCriteriaList,
                )
                gen_kwargs = state.build_gen_kwargs(
                    req,
                    {
                        **inputs,
                        "streamer": streamer,
                        "stopping_criteria": stopping_criteria,
                    },
                )
                return streamer, gen_kwargs, attempt_stop

            def _start_worker(streamer: Any, gen_kwargs: Dict[str, Any], err_box: List[BaseException]) -> threading.Thread:
                def _worker() -> None:
                    try:
                        with state.torch.inference_mode():
                            state.model.generate(**gen_kwargs)
                    except BaseException as exc:
                        err_box.append(exc)
                        streamer.end()

                t = threading.Thread(target=_worker, daemon=True)
                t.start()
                return t

            with state.lock:
                # 先完成输入准备与参数校验；若 DirectML FP16 报错则回退 FP32 并重试一次。
                while True:
                    try:
                        streamer, gen_kwargs, stop_event = _prepare_attempt()
                        break
                    except Exception as exc:
                        if not retried_fp32:
                            try:
                                if _try_dml_fp32_fallback(state, exc):
                                    retried_fp32 = True
                                    continue
                            except Exception as fallback_exc:
                                sys.stderr.write(f"[torch_server_helper] 流式 FP32 回退失败: {type(fallback_exc).__name__}: {fallback_exc}\n")
                                self._send_error(500, f"{type(fallback_exc).__name__}: {fallback_exc}", err_type="server_error")
                                return
                        sys.stderr.write(f"[torch_server_helper] 流式输入准备失败: {type(exc).__name__}: {exc}\n")
                        self._send_error(500, f"{type(exc).__name__}: {exc}", err_type="server_error")
                        return

                try:
                    accumulated = ""
                    emitted_len = 0
                    max_stop_len = max((len(s) for s in stop_strings), default=0)
                    stopped = False

                    while True:
                        gen_error = []
                        thread = _start_worker(streamer, gen_kwargs, gen_error)
                        first_piece: Optional[str] = None
                        for piece in streamer:
                            if not piece:
                                continue
                            first_piece = piece
                            break

                        if first_piece is None and gen_error:
                            stop_event.set()
                            thread.join()
                            thread = None
                            if not retried_fp32:
                                try:
                                    fell_back = _try_dml_fp32_fallback(state, gen_error[0])
                                except Exception as fallback_exc:
                                    sys.stderr.write(f"[torch_server_helper] 流式 FP32 回退失败: {type(fallback_exc).__name__}: {fallback_exc}\n")
                                    self._send_error(500, f"{type(fallback_exc).__name__}: {fallback_exc}", err_type="server_error")
                                    return
                                if fell_back:
                                    retried_fp32 = True
                                    try:
                                        streamer, gen_kwargs, stop_event = _prepare_attempt()
                                        continue
                                    except Exception as exc:
                                        sys.stderr.write(f"[torch_server_helper] 流式 FP32 回退准备失败: {type(exc).__name__}: {exc}\n")
                                        self._send_error(500, f"{type(exc).__name__}: {exc}", err_type="server_error")
                                        return
                            err = gen_error[0]
                            sys.stderr.write(f"[torch_server_helper] 流式首帧生成失败: {type(err).__name__}: {err}\n")
                            self._send_error(500, f"{type(err).__name__}: {err}", err_type="server_error")
                            return
                        break

                    # 首个 token 已就绪（或生成已无错结束），此时才提交 200 SSE 响应头。
                    _send_sse_headers()
                    headers_sent = True

                    def _emit_piece(piece: str) -> bool:
                        nonlocal accumulated, emitted_len, stopped
                        accumulated += piece
                        if stop_strings:
                            trimmed, hit = apply_stop_strings(accumulated, stop_strings)
                            if hit:
                                tail = trimmed[emitted_len:]
                                if tail:
                                    _write_sse(format_sse_chunk(completion_id, model_id, created, content=tail))
                                stopped = True
                                stop_event.set()
                                return True
                            safe_end = max(emitted_len, len(accumulated) - max_stop_len)
                            if safe_end > emitted_len:
                                _write_sse(
                                    format_sse_chunk(
                                        completion_id,
                                        model_id,
                                        created,
                                        content=accumulated[emitted_len:safe_end],
                                    )
                                )
                                emitted_len = safe_end
                        else:
                            _write_sse(format_sse_chunk(completion_id, model_id, created, content=piece))
                            emitted_len = len(accumulated)
                        return False

                    if first_piece is not None:
                        if not _emit_piece(first_piece):
                            for piece in streamer:
                                if not piece:
                                    continue
                                if _emit_piece(piece):
                                    break

                    if not stopped and stop_strings and len(accumulated) > emitted_len:
                        _write_sse(
                            format_sse_chunk(
                                completion_id,
                                model_id,
                                created,
                                content=accumulated[emitted_len:],
                            )
                        )
                except (BrokenPipeError, ConnectionResetError):
                    stop_event.set()
                    return
                except Exception as exc:
                    stop_event.set()
                    gen_error.append(exc)
                finally:
                    # 必须在持有 state.lock 的前提下通知生成线程停止并等待其彻底退出，避免并发调用 model.generate。
                    stop_event.set()
                    if thread is not None:
                        thread.join()

            if not headers_sent and gen_error:
                err = gen_error[0]
                sys.stderr.write(f"[torch_server_helper] 流式响应头发送前异常: {type(err).__name__}: {err}\n")
                self._send_error(500, f"{type(err).__name__}: {err}", err_type="server_error")
                return

            if headers_sent and gen_error:
                err = gen_error[0]
                sys.stderr.write(f"[torch_server_helper] 流式生成异常: {err}\n")
                _write_sse(
                    f"data: {json.dumps({'error': {'message': f'{type(err).__name__}: {err}', 'type': 'server_error'}}, ensure_ascii=False)}\n\n"
                )
                _write_sse(SSE_DONE)
                return

            if headers_sent:
                _write_sse(format_sse_chunk(completion_id, model_id, created, finish_reason="stop"))
                _write_sse(SSE_DONE)

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PyTorch/Transformers 本地 OpenAI 兼容推理服务")
    parser.add_argument("--model", required=True, help="底座模型本地路径")
    parser.add_argument("--adapter-path", default="", help="可选 PEFT LoRA Adapter 目录路径")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, required=True, help="监听端口")
    parser.add_argument("--provider", default="cpu", help="计算后端（cuda|xpu|rocm|directml|cpu）")
    parser.add_argument("--gpu-index", type=int, default=0, help="GPU 设备序号")
    parser.add_argument("--model-id", default="", help="对外暴露的模型 ID（默认取模型目录名）")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    model_path = os.path.expanduser(args.model.strip())
    adapter_path = os.path.expanduser(args.adapter_path.strip()) if args.adapter_path else ""
    model_id = (args.model_id or "").strip() or os.path.basename(os.path.normpath(model_path)) or "local-model"

    state = _TorchModelState(
        model_path=model_path,
        adapter_path=adapter_path,
        provider=args.provider,
        gpu_index=args.gpu_index,
        model_id=model_id,
    )

    server = ThreadingHTTPServer((args.host, int(args.port)), _make_handler(state))

    def _shutdown(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    sys.stderr.write(
        f"[torch_server_helper] 服务已启动: http://{args.host}:{args.port} model={model_id} provider={state.provider}\n"
    )
    sys.stderr.flush()
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
