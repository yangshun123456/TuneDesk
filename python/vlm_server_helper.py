#!/usr/bin/env python3
"""macOS Apple Silicon 本地 VLM（mlx-vlm）OpenAI 兼容推理服务。

提供端点：
- GET  /health
- GET  /v1/models
- POST /v1/chat/completions（支持 stream: true SSE 流式与非流式 JSON，以及 base64 image_url）
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import signal
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from torch_server_helper import (  # noqa: E402
    MAX_REQUEST_BODY_BYTES,
    SSE_DONE,
    _normalize_stop,
    apply_stop_strings,
    cleanup_temp_files,
    decode_image_data_url,  # noqa: F401
    format_completion_response,
    format_models_response,
    format_sse_chunk,
    is_vlm_model_dir,  # noqa: F401
    materialize_data_urls_to_tempfiles,
    parse_multimodal_messages,
    validate_chat_messages,
)


def _extract_plain_prompt(messages: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            texts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
            content_str = "\n".join(t for t in texts if t)
        else:
            content_str = str(content or "")
        lines.append(f"{role}: {content_str}")
    lines.append("assistant:")
    return "\n".join(lines)


class _MLXVLMState:
    def __init__(self, model_path: str, adapter_path: str, model_id: str):
        from mlx_vlm import load  # type: ignore
        from mlx_vlm.utils import load_config  # type: ignore

        self.model_id = model_id
        self.created = int(time.time())
        self.lock = threading.Lock()
        self.config = load_config(model_path)
        if adapter_path:
            self.model, self.processor = load(model_path, adapter_path=adapter_path)
        else:
            self.model, self.processor = load(model_path)

    def build_prompt(self, norm_messages: List[Dict[str, Any]], num_images: int) -> str:
        try:
            from mlx_vlm.prompt_utils import apply_chat_template  # type: ignore

            rendered = apply_chat_template(self.processor, self.config, norm_messages, num_images=num_images)
            if isinstance(rendered, str):
                return rendered
        except Exception as exc:
            sys.stderr.write(f"[vlm_server_helper] apply_chat_template 回退拼接: {exc}\n")
        return _extract_plain_prompt(norm_messages)


def _make_handler(state: Any):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[vlm_server_helper] {self.address_string()} - {fmt % args}\n")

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
                self._send_json(200, {"status": "ok", "is_vlm": True})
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

            stream = bool(req.get("stream", False))
            stop_strings = _normalize_stop(req.get("stop"))
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            model_id = str(req.get("model") or state.model_id)

            temp_paths: List[str] = []
            headers_sent = {"value": False}
            try:
                norm_messages, image_urls = parse_multimodal_messages(messages)
                if image_urls:
                    temp_paths = materialize_data_urls_to_tempfiles(image_urls)
                if stream:
                    self._handle_stream(
                        req,
                        norm_messages,
                        temp_paths,
                        stop_strings,
                        completion_id,
                        model_id,
                        created,
                        headers_sent,
                    )
                else:
                    self._handle_sync(req, norm_messages, temp_paths, stop_strings, completion_id, model_id, created)
            except ValueError as exc:
                if not headers_sent["value"]:
                    self._send_error(400, str(exc))
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                sys.stderr.write(f"[vlm_server_helper] 推理失败: {type(exc).__name__}: {exc}\n")
                if not headers_sent["value"]:
                    self._send_error(500, f"{type(exc).__name__}: {exc}", err_type="server_error")
            finally:
                cleanup_temp_files(temp_paths)

        def _gen_params(self, req: Dict[str, Any]) -> Dict[str, Any]:
            try:
                max_tokens = max(1, int(req.get("max_tokens", 512)))
            except (TypeError, ValueError):
                max_tokens = 512
            try:
                temp = max(0.0, float(req.get("temperature", 0.7)))
            except (TypeError, ValueError):
                temp = 0.7
            return {"max_tokens": max_tokens, "temp": temp}

        def _handle_sync(
            self,
            req: Dict[str, Any],
            norm_messages: List[Dict[str, Any]],
            temp_paths: List[str],
            stop_strings: List[str],
            completion_id: str,
            model_id: str,
            created: int,
        ) -> None:
            from mlx_vlm import generate  # type: ignore

            params = self._gen_params(req)
            with state.lock:
                prompt = state.build_prompt(norm_messages, num_images=len(temp_paths))
                out = generate(
                    state.model,
                    state.processor,
                    prompt,
                    image=temp_paths or None,
                    max_tokens=params["max_tokens"],
                    temp=params["temp"],
                    verbose=False,
                )
            text = out.text if hasattr(out, "text") else str(out)
            text, _ = apply_stop_strings(text, stop_strings)
            self._send_json(
                200,
                format_completion_response(completion_id, model_id, created, text, 0, len(text), "stop"),
            )

        def _handle_stream(
            self,
            req: Dict[str, Any],
            norm_messages: List[Dict[str, Any]],
            temp_paths: List[str],
            stop_strings: List[str],
            completion_id: str,
            model_id: str,
            created: int,
            headers_sent: Optional[Dict[str, bool]] = None,
        ) -> None:
            params = self._gen_params(req)

            def _write_sse(chunk: str) -> None:
                self.wfile.write(chunk.encode("utf-8"))
                self.wfile.flush()

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            if headers_sent is not None:
                headers_sent["value"] = True
            _write_sse(format_sse_chunk(completion_id, model_id, created, role="assistant"))

            try:
                from mlx_vlm import stream_generate  # type: ignore

                accumulated = ""
                emitted_len = 0
                max_stop_len = max((len(s) for s in stop_strings), default=0)
                stopped = False

                with state.lock:
                    prompt = state.build_prompt(norm_messages, num_images=len(temp_paths))
                    for item in stream_generate(
                        state.model,
                        state.processor,
                        prompt,
                        image=temp_paths or None,
                        max_tokens=params["max_tokens"],
                        temp=params["temp"],
                    ):
                        piece = item.text if hasattr(item, "text") else str(item)
                        if not piece:
                            continue
                        accumulated += piece
                        if stop_strings:
                            trimmed, hit = apply_stop_strings(accumulated, stop_strings)
                            if hit:
                                tail = trimmed[emitted_len:]
                                if tail:
                                    _write_sse(format_sse_chunk(completion_id, model_id, created, content=tail))
                                stopped = True
                                break
                            safe_end = max(emitted_len, len(accumulated) - max_stop_len)
                            if safe_end > emitted_len:
                                _write_sse(
                                    format_sse_chunk(
                                        completion_id, model_id, created, content=accumulated[emitted_len:safe_end]
                                    )
                                )
                                emitted_len = safe_end
                        else:
                            _write_sse(format_sse_chunk(completion_id, model_id, created, content=piece))
                            emitted_len = len(accumulated)

                if not stopped and stop_strings and len(accumulated) > emitted_len:
                    _write_sse(
                        format_sse_chunk(completion_id, model_id, created, content=accumulated[emitted_len:])
                    )
                _write_sse(format_sse_chunk(completion_id, model_id, created, finish_reason="stop"))
                _write_sse(SSE_DONE)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                sys.stderr.write(f"[vlm_server_helper] 流式异常: {exc}\n")
                _write_sse(
                    f"data: {json.dumps({'error': {'message': f'{type(exc).__name__}: {exc}', 'type': 'server_error'}}, ensure_ascii=False)}\n\n"
                )
                _write_sse(SSE_DONE)

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="macOS mlx-vlm 本地 OpenAI 兼容推理服务")
    parser.add_argument("--model", required=True, help="VLM 模型本地目录")
    parser.add_argument("--adapter-path", default="", help="可选 LoRA Adapter 目录")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, required=True, help="监听端口")
    parser.add_argument("--model-id", default="", help="对外暴露的模型 ID")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    model_path = os.path.expanduser(args.model.strip())
    adapter_path = os.path.expanduser(args.adapter_path.strip()) if args.adapter_path else ""
    model_id = (args.model_id or "").strip() or os.path.basename(os.path.normpath(model_path)) or "local-vlm"

    state = _MLXVLMState(model_path=model_path, adapter_path=adapter_path, model_id=model_id)
    server = ThreadingHTTPServer((args.host, int(args.port)), _make_handler(state))

    def _shutdown(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    sys.stderr.write(f"[vlm_server_helper] 服务已启动: http://{args.host}:{args.port} model={model_id}\n")
    sys.stderr.flush()
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
