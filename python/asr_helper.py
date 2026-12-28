#!/usr/bin/env python3
"""本地语音转文字（ASR）辅助脚本：基于 faster-whisper 实现环境探测与流式转写。

所有结构化结果以单行 JSON 写入原始 stdout，第三方库输出统一重定向到 stderr。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["NO_COLOR"] = "1"

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}
MAX_AUDIO_BYTES = 500 * 1024 * 1024
ALLOWED_MODELS = {"tiny", "base", "small", "medium", "large-v3-turbo"}
ALLOWED_LANGUAGES = {"auto", "zh", "en", "ja"}
ALLOWED_DEVICES = {"auto", "cpu", "cuda"}

_REAL_STDOUT = sys.stdout
_CUDA_ERR_KEYWORDS = (
    "cudnn",
    "cublas",
    "libcuda",
    "nvcuda",
    "cuda",
    "could not locate",
    "cannot load",
    "shared library",
    "dll",
    "no gpu",
)


def emit(payload: Dict[str, Any]) -> None:
    """向原始 stdout 原子输出单行 JSON。"""
    _REAL_STDOUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()


def fail(message: str, code: int = 1) -> None:
    emit({"event": "error", "message": message})
    sys.exit(code)


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        fail(f"参数错误：{message}", code=2)


def validate_audio_file(audio_path: str) -> Path:
    """校验音频文件路径、扩展名（wav/mp3/m4a/flac/ogg/webm）及 500 MiB 上限。"""
    raw = (audio_path or "").strip()
    if not raw:
        raise ValueError("音频文件路径不能为空。")
    path = Path(raw)
    if not path.is_file():
        raise ValueError(f"找不到音频文件：{audio_path}")
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"不支持的音频格式 {ext or '(无扩展名)'}：仅支持 wav、mp3、m4a、flac、ogg、webm。"
        )
    size = os.path.getsize(str(path))
    if size <= 0:
        raise ValueError("音频文件为空，无法转写。")
    if size > MAX_AUDIO_BYTES:
        raise ValueError("音频文件超过 500 MiB 上限，请先分段裁剪后重试。")
    return path


def _is_cuda_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(kw in msg for kw in _CUDA_ERR_KEYWORDS)


def _compute_type_for(device: str) -> str:
    return "float16" if device == "cuda" else "int8"


def run_transcribe(
    audio_path: str,
    model_name: str,
    language: str,
    device: str,
    cache_dir: str,
    model_cls: Optional[Any] = None,
    emit_fn: Callable[[Dict[str, Any]], None] = emit,
) -> Dict[str, Any]:
    """执行 ASR 转写并通过 emit_fn 推送 progress / warning / segment / done 事件。"""
    path = validate_audio_file(audio_path)

    model_key = (model_name or "small").strip()
    if model_key not in ALLOWED_MODELS:
        raise ValueError(f"不支持的 ASR 模型规格：{model_key}")

    lang_key = (language or "auto").strip().lower()
    if lang_key not in ALLOWED_LANGUAGES:
        raise ValueError(f"不支持的语言选项：{lang_key}")

    dev_key = (device or "cpu").strip().lower()
    if dev_key not in ALLOWED_DEVICES:
        raise ValueError(f"不支持的计算设备：{dev_key}")

    cache_path = (cache_dir or "").strip()
    if cache_path:
        os.makedirs(cache_path, exist_ok=True)

    using_default_cls = model_cls is None
    if model_cls is None:
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "未安装 faster-whisper：请先在「语音工具」或「环境设置」中一键安装语音识别环境。"
            ) from exc
        model_cls = WhisperModel

    target_device = dev_key
    if dev_key == "auto":
        # macOS Apple Silicon 上 ctranslate2 无 CUDA/MPS 后端，真实运行时直接使用 CPU int8
        if using_default_cls and sys.platform == "darwin":
            target_device = "cpu"
        else:
            target_device = "cuda"

    lang_arg = None if lang_key == "auto" else lang_key
    device_used = target_device
    compute_type = _compute_type_for(device_used)

    def _run_with_device(dev: str, ctype: str):
        emit_fn({
            "event": "progress",
            "message": f"正在加载 Whisper 模型 {model_key}（{dev}/{ctype}），首次使用将自动下载权重...",
        })
        kwargs: Dict[str, Any] = {"device": dev, "compute_type": ctype}
        if cache_path:
            kwargs["download_root"] = cache_path
        model = model_cls(model_key, **kwargs)
        emit_fn({"event": "progress", "message": "模型已就绪，正在转写音频..."})
        return model.transcribe(str(path), language=lang_arg)

    segments_out: List[Dict[str, Any]] = []
    text_parts: List[str] = []
    detected_lang = lang_key if lang_key != "auto" else ""
    duration_sec = 0.0

    def _consume(seg_iter: Any, info: Any) -> None:
        nonlocal detected_lang, duration_sec
        if info is not None:
            detected_lang = str(getattr(info, "language", "") or detected_lang)
            try:
                duration_sec = float(getattr(info, "duration", 0.0) or 0.0)
            except (TypeError, ValueError):
                duration_sec = 0.0
        for seg in seg_iter:
            seg_text = (getattr(seg, "text", "") or "").strip()
            if not seg_text:
                continue
            item = {
                "start": round(float(getattr(seg, "start", 0.0) or 0.0), 3),
                "end": round(float(getattr(seg, "end", 0.0) or 0.0), 3),
                "text": seg_text,
            }
            segments_out.append(item)
            text_parts.append(seg_text)
            emit_fn({"event": "segment", **item})

    try:
        seg_iter, info = _run_with_device(device_used, compute_type)
        _consume(seg_iter, info)
    except Exception as exc:
        if dev_key == "auto" and device_used == "cuda" and not segments_out and _is_cuda_error(exc):
            emit_fn({
                "event": "warning",
                "message": f"CUDA 不可用或缺少 cudnn/cublas 动态库（{exc}），已自动回退到 CPU (int8) 模式继续转写。",
            })
            device_used = "cpu"
            compute_type = "int8"
            seg_iter, info = _run_with_device(device_used, compute_type)
            _consume(seg_iter, info)
        else:
            raise

    result = {
        "event": "done",
        "text": " ".join(text_parts).strip(),
        "language": detected_lang,
        "duration_sec": round(duration_sec, 3),
        "device_used": device_used,
        "segments": segments_out,
    }
    emit_fn(result)
    return result


def _load_stream_core():
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import asr_stream_core  # type: ignore

    return asr_stream_core


def run_stream(
    model_name: str,
    language: str = "auto",
    device: str = "cpu",
    cache_dir: str = "",
    vad_threshold: float = 0.012,
    partial_interval_ms: int = 800,
    model_cls: Optional[Any] = None,
    stdin_iter: Optional[Iterable[str]] = None,
    emit_fn: Callable[[Dict[str, Any]], None] = emit,
) -> Dict[str, Any]:
    """常驻加载一次 WhisperModel，进入 stdin/stdout JSONL 流式转写循环。"""
    model_key = (model_name or "small").strip()
    if model_key not in ALLOWED_MODELS:
        raise ValueError(f"不支持的 ASR 模型规格：{model_key}")
    lang_key = (language or "auto").strip().lower()
    if lang_key not in ALLOWED_LANGUAGES:
        raise ValueError(f"不支持的语言选项：{lang_key}")
    dev_key = (device or "cpu").strip().lower()
    if dev_key not in ALLOWED_DEVICES:
        raise ValueError(f"不支持的计算设备：{dev_key}")

    cache_path = (cache_dir or "").strip()
    if cache_path:
        os.makedirs(cache_path, exist_ok=True)

    using_default_cls = model_cls is None
    if model_cls is None:
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "未安装 faster-whisper：请先在「语音工具」或「环境设置」中一键安装语音识别环境。"
            ) from exc
        model_cls = WhisperModel

    target_device = dev_key
    if dev_key == "auto":
        target_device = "cpu" if (using_default_cls and sys.platform == "darwin") else "cuda"

    device_used = target_device
    compute_type = _compute_type_for(device_used)

    def _load(dev: str, ctype: str):
        emit_fn({
            "event": "progress",
            "message": f"正在加载 Whisper 模型 {model_key}（{dev}/{ctype}），首次使用将自动下载权重...",
        })
        kwargs: Dict[str, Any] = {"device": dev, "compute_type": ctype}
        if cache_path:
            kwargs["download_root"] = cache_path
        return model_cls(model_key, **kwargs)

    try:
        model = _load(device_used, compute_type)
    except Exception as exc:
        if dev_key == "auto" and device_used == "cuda" and _is_cuda_error(exc):
            emit_fn({
                "event": "warning",
                "message": f"CUDA 不可用或缺少 cudnn/cublas 动态库（{exc}），已自动回退到 CPU (int8) 模式继续实时转写。",
            })
            device_used = "cpu"
            compute_type = "int8"
            model = _load(device_used, compute_type)
        else:
            raise

    core = _load_stream_core()
    lang_arg = None if lang_key == "auto" else lang_key
    first_infer_done = False

    def _run_model(pcm_bytes: bytes) -> Tuple[str, str]:
        with core.write_pcm16_wav(pcm_bytes, sample_rate=core.SAMPLE_RATE) as wav_path:
            seg_iter, info = model.transcribe(wav_path, language=lang_arg, vad_filter=False)
            parts: List[str] = []
            for seg in seg_iter:
                t = (getattr(seg, "text", "") or "").strip()
                if t:
                    parts.append(t)
            detected = str(getattr(info, "language", "") or (lang_key if lang_key != "auto" else "")).strip()
            return " ".join(parts).strip(), detected

    def _transcribe_pcm(pcm_bytes: bytes) -> Tuple[str, str]:
        nonlocal model, device_used, compute_type, first_infer_done
        try:
            res = _run_model(pcm_bytes)
            first_infer_done = True
            return res
        except Exception as exc:
            if not first_infer_done and dev_key == "auto" and device_used == "cuda" and _is_cuda_error(exc):
                emit_fn({
                    "event": "warning",
                    "message": f"CUDA 首次推理不可用或缺少 cudnn/cublas 动态库（{exc}），已自动回退到 CPU (int8) 模式继续实时转写。",
                })
                device_used = "cpu"
                compute_type = "int8"
                model = _load(device_used, compute_type)
                res = _run_model(pcm_bytes)
                first_infer_done = True
                return res
            raise

    emit_fn({"event": "ready", "device_used": device_used})
    return core.run_stream_loop(
        stdin_iter if stdin_iter is not None else sys.stdin,
        _transcribe_pcm,
        emit_fn,
        device_used=device_used,
        device_used_fn=lambda: device_used,
        partial_interval_ms=int(partial_interval_ms),
        rms_threshold=float(vad_threshold),
    )


def cmd_probe() -> None:
    has_fw = importlib.util.find_spec("faster_whisper") is not None
    emit({"event": "probe", "faster_whisper": has_fw})


def main(argv: Optional[List[str]] = None) -> None:
    global _REAL_STDOUT
    _REAL_STDOUT = sys.stdout
    sys.stdout = sys.stderr

    parser = _JsonArgumentParser(description="TuneDesk ASR Helper")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("probe")

    tr = sub.add_parser("transcribe")
    tr.add_argument("--audio", required=True)
    tr.add_argument("--model", default="small")
    tr.add_argument("--language", default="auto")
    tr.add_argument("--device", default="cpu")
    tr.add_argument("--cache-dir", default="")

    st = sub.add_parser("stream")
    st.add_argument("--model", default="small")
    st.add_argument("--language", default="auto")
    st.add_argument("--device", default="cpu")
    st.add_argument("--cache-dir", default="")
    st.add_argument("--vad-threshold", type=float, default=0.012)
    st.add_argument("--partial-interval-ms", type=int, default=800)

    args = parser.parse_args(argv)
    if args.command == "probe":
        cmd_probe()
        return
    if args.command == "transcribe":
        try:
            run_transcribe(
                audio_path=args.audio,
                model_name=args.model,
                language=args.language,
                device=args.device,
                cache_dir=args.cache_dir,
            )
        except Exception as exc:
            fail(str(exc))
        return
    if args.command == "stream":
        try:
            run_stream(
                model_name=args.model,
                language=args.language,
                device=args.device,
                cache_dir=args.cache_dir,
                vad_threshold=args.vad_threshold,
                partial_interval_ms=args.partial_interval_ms,
            )
        except Exception as exc:
            fail(str(exc))
        return
    fail("缺少子命令：仅支持 probe / transcribe / stream。", code=2)


if __name__ == "__main__":
    main()
