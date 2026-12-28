#!/usr/bin/env python3
"""本地 Qwen3-ASR / Qwen3-TTS 辅助脚本（支持 mlx-audio 与官方 qwen-asr/qwen-tts 双后端）。

所有结构化事件以单行 JSON 写入原始 stdout，第三方库杂项输出统一重定向至 stderr。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
import wave

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("NO_COLOR", "1")
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}
ALLOWED_BACKENDS = {"mlx", "torch"}
ALLOWED_DEVICES = {"auto", "cpu", "cuda", "mps"}
ALLOWED_TTS_VARIANTS = {"custom_voice", "voice_design", "base"}
MAX_ASR_AUDIO_BYTES = 500 * 1024 * 1024
MAX_REF_AUDIO_BYTES = 50 * 1024 * 1024
MAX_TEXT_CHARS = 5000
DEFAULT_SAMPLE_RATE = 24000

_REAL_STDOUT = sys.stdout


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


def _pkg_version(name: str) -> str:
    try:
        return str(importlib.metadata.version(name) or "")
    except importlib.metadata.PackageNotFoundError:
        return ""


def translate_runtime_error(exc: Exception) -> str:
    """将常见底层运行错误（如 Windows 缺 sox、缺 av、参考文本必填）转为中文排查建议。"""
    raw = str(exc or "").strip()
    low = raw.lower()
    if "sox" in low and ("not found" in low or "no such file" in low or "winerror 2" in low or "cannot find" in low):
        return (
            "系统缺少 sox 音频工具，Qwen 语音库在当前音频处理路径中触发了 sox 调用。"
            "请先确认环境已安装 av（PyAV），或尝试转换为标准 PCM WAV 音频 / 安装系统 sox 后重试。"
            f"（原始错误：{raw}）"
        )
    if "ref_text" in low and ("required" in low or "empty" in low or "must" in low):
        return f"当前模型后端要求填写参考文本（ref_text），请补充参考音频对应的逐字稿后重试。（原始错误：{raw}）"
    return raw or type(exc).__name__


def validate_model_dir(model_dir: str) -> Path:
    raw = (model_dir or "").strip()
    if not raw:
        raise ValueError("模型目录路径不能为空。")
    path = Path(raw)
    if not path.is_dir():
        raise ValueError(f"找不到本地模型目录：{model_dir}")
    if not (path / "config.json").is_file():
        raise ValueError(f"模型目录缺少 config.json：{model_dir}")
    return path


def validate_audio_file(audio_path: str, max_bytes: int, label: str = "音频") -> Path:
    raw = (audio_path or "").strip()
    if not raw:
        raise ValueError(f"{label}文件路径不能为空。")
    path = Path(raw)
    if not path.is_file():
        raise ValueError(f"找不到{label}文件：{audio_path}")
    ext = path.suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        raise ValueError(
            f"不支持的{label}格式 {ext or '(无扩展名)'}：仅支持 wav、mp3、m4a、flac、ogg、webm。"
        )
    size = os.path.getsize(str(path))
    if size <= 0:
        raise ValueError(f"{label}文件为空。")
    if size > max_bytes:
        limit_mib = max_bytes // (1024 * 1024)
        raise ValueError(f"{label}文件超过 {limit_mib} MiB 上限，请裁剪或分段后重试。")
    return path


def _is_standard_mono_s16_wav(path: Path, target_sr: int) -> bool:
    if path.suffix.lower() != ".wav":
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == target_sr
                and wf.getcomptype() == "NONE"
            )
    except Exception:
        return False


def _pcm_frame_to_bytes(frame: Any) -> bytes:
    arr = frame.to_ndarray()
    if hasattr(arr, "tobytes"):
        return bytes(arr.tobytes())
    flat: List[int] = []
    if isinstance(arr, (list, tuple)):
        for row in arr:
            if isinstance(row, (list, tuple)):
                flat.extend(int(max(-32768, min(32767, int(v)))) for v in row)
            else:
                flat.append(int(max(-32768, min(32767, int(row)))))
    if not flat:
        return b""
    return struct.pack(f"<{len(flat)}h", *flat)


@contextmanager
def prepared_audio_wav(audio_path: str, target_sr: int = 16000) -> Iterator[str]:
    """使用 PyAV 将任意受支持音频容器预解码为临时单声道 s16 PCM WAV，并在退出时清理。"""
    src = Path(audio_path)
    if _is_standard_mono_s16_wav(src, target_sr):
        yield str(src)
        return

    try:
        import av  # type: ignore
    except ImportError as exc:
        if src.suffix.lower() == ".wav":
            yield str(src)
            return
        raise RuntimeError(
            "未安装 av（PyAV），无法解码非 WAV 格式音频（如 m4a / webm / ogg / mp3）。"
            "请在「语音工具」或「环境设置」中修复/重装语音环境后再试。"
        ) from exc

    fd, tmp_path = tempfile.mkstemp(prefix="tunedesk-audio-", suffix=".wav")
    os.close(fd)
    try:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=target_sr)
        wrote_any = False
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(target_sr)
            with av.open(str(src), mode="r") as container:
                if not getattr(container.streams, "audio", None):
                    raise ValueError("所选文件不包含有效音轨。")
                for frame in container.decode(audio=0):
                    out_frames = resampler.resample(frame)
                    if out_frames is None:
                        continue
                    if not isinstance(out_frames, (list, tuple)):
                        out_frames = [out_frames]
                    for out_frame in out_frames:
                        pcm = _pcm_frame_to_bytes(out_frame)
                        if pcm:
                            wf.writeframes(pcm)
                            wrote_any = True
                # 刷新重采样器尾帧，避免短音频或非整数倍采样率丢失末尾采样
                tail_frames = resampler.resample(None)
                if tail_frames:
                    if not isinstance(tail_frames, (list, tuple)):
                        tail_frames = [tail_frames]
                    for out_frame in tail_frames:
                        if out_frame is None:
                            continue
                        pcm = _pcm_frame_to_bytes(out_frame)
                        if pcm:
                            wf.writeframes(pcm)
                            wrote_any = True
        if not wrote_any:
            raise ValueError("音频解码后为空，请确认文件未损坏。")
        yield tmp_path
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _resolve_torch_device_order(device: str, torch_mod: Any) -> List[str]:
    dev_key = (device or "auto").strip().lower()
    if dev_key == "cpu":
        return ["cpu"]
    if dev_key == "cuda":
        return ["cuda", "cpu"] if not _cuda_available(torch_mod) else ["cuda"]
    if dev_key == "mps":
        return ["mps"]
    # auto
    order: List[str] = []
    if _cuda_available(torch_mod):
        order.append("cuda")
    elif _mps_available(torch_mod):
        order.append("mps")
    order.append("cpu")
    return order


def _cuda_available(torch_mod: Any) -> bool:
    cuda_obj = getattr(torch_mod, "cuda", None)
    fn = getattr(cuda_obj, "is_available", None) if cuda_obj is not None else None
    try:
        return bool(fn()) if callable(fn) else False
    except Exception:
        return False


def _mps_available(torch_mod: Any) -> bool:
    backends = getattr(torch_mod, "backends", None)
    mps = getattr(backends, "mps", None) if backends is not None else None
    fn = getattr(mps, "is_available", None) if mps is not None else None
    try:
        return bool(fn()) if callable(fn) else False
    except Exception:
        return False


def _torch_dtype(torch_mod: Any, dev: str) -> Any:
    if dev == "cuda":
        return getattr(torch_mod, "bfloat16", getattr(torch_mod, "float16", None))
    if dev == "mps":
        return getattr(torch_mod, "float16", getattr(torch_mod, "float32", None))
    return getattr(torch_mod, "float32", None)


def _merge_audio_chunks(chunks: List[Any]) -> Any:
    if not chunks:
        raise RuntimeError("模型未生成任何音频数据。")
    try:
        import numpy as np  # type: ignore

        arrays = [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks]
        return np.concatenate(arrays)
    except Exception:
        merged: List[float] = []
        for chunk in chunks:
            if hasattr(chunk, "tolist"):
                raw = chunk.tolist()
            else:
                raw = chunk
            if isinstance(raw, list) and raw and isinstance(raw[0], list):
                for sub in raw:
                    merged.extend(float(x) for x in sub)
            else:
                merged.extend(float(x) for x in raw)
        return merged


def _normalize_lang_arg(language: str) -> Optional[str]:
    cleaned = (language or "").strip()
    if not cleaned or cleaned.lower() == "auto":
        return None
    mapping = {
        "zh": "Chinese",
        "chinese": "Chinese",
        "en": "English",
        "english": "English",
        "yue": "Cantonese",
        "cantonese": "Cantonese",
        "ja": "Japanese",
        "japanese": "Japanese",
        "ko": "Korean",
        "korean": "Korean",
    }
    return mapping.get(cleaned.lower(), cleaned)


def _extract_segments(raw_segments: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not raw_segments:
        return out
    for seg in raw_segments:
        if isinstance(seg, dict):
            text = str(seg.get("text") or "").strip()
            start = seg.get("start")
            end = seg.get("end")
        else:
            text = str(getattr(seg, "text", "") or "").strip()
            start = getattr(seg, "start", None)
            end = getattr(seg, "end", None)
        if not text:
            continue
        try:
            start_f = round(float(start or 0.0), 3)
            end_f = round(float(end or 0.0), 3)
        except (TypeError, ValueError):
            start_f, end_f = 0.0, 0.0
        out.append({"start": start_f, "end": end_f, "text": text})
    return out


def run_asr(
    backend: str,
    model_dir: str,
    audio_path: str,
    language: str = "auto",
    device: str = "auto",
    mlx_loader: Optional[Callable[[str], Any]] = None,
    torch_mod: Optional[Any] = None,
    qwen_asr_cls: Optional[Any] = None,
    emit_fn: Callable[[Dict[str, Any]], None] = emit,
) -> Dict[str, Any]:
    """执行 Qwen3-ASR 本地模型转写（mlx / torch 双后端）。"""
    backend_key = (backend or "").strip().lower()
    if backend_key not in ALLOWED_BACKENDS:
        raise ValueError(f"不支持的后端类型：{backend}")
    dev_key = (device or "auto").strip().lower()
    if dev_key not in ALLOWED_DEVICES:
        raise ValueError(f"不支持的计算设备：{device}")

    mpath = validate_model_dir(model_dir)
    apath = validate_audio_file(audio_path, MAX_ASR_AUDIO_BYTES, label="音频")
    lang_arg = _normalize_lang_arg(language)

    with prepared_audio_wav(str(apath), target_sr=16000) as wav_path:
        if backend_key == "mlx":
            if mlx_loader is None:
                try:
                    from mlx_audio.stt import load as _mlx_stt_load  # type: ignore
                except ImportError as exc:
                    raise RuntimeError(
                        "未安装 mlx-audio：请先在「语音工具」或「环境设置」中一键安装 mlx-audio-venv。"
                    ) from exc
                mlx_loader = _mlx_stt_load
            emit_fn({"event": "progress", "message": "正在加载本地 Qwen3-ASR 模型（MLX / Metal）..."})
            model = mlx_loader(str(mpath))
            emit_fn({"event": "progress", "message": "正在转写音频..."})
            gen_kwargs: Dict[str, Any] = {}
            if lang_arg:
                gen_kwargs["language"] = lang_arg
            raw_res = model.generate(wav_path, **gen_kwargs)
            full_text = str(getattr(raw_res, "text", "") or "").strip()
            detected_lang = str(getattr(raw_res, "language", "") or (lang_arg or "")).strip()
            segments = _extract_segments(getattr(raw_res, "segments", None))
            has_ts = len(segments) > 0 and any(s["end"] > s["start"] for s in segments)
            if has_ts:
                for seg in segments:
                    emit_fn({"event": "segment", **seg})
            elif full_text:
                seg_item = {"start": 0.0, "end": 0.0, "text": full_text}
                segments = [seg_item]
                emit_fn({"event": "segment", **seg_item})
            duration = max((s["end"] for s in segments), default=0.0) if has_ts else 0.0
            result = {
                "event": "done",
                "text": full_text,
                "language": detected_lang,
                "duration_sec": round(float(duration), 3),
                "device_used": "mlx",
                "has_timestamps": has_ts,
                "segments": segments,
            }
            emit_fn(result)
            return result

        # torch (qwen-asr) 分支
        if torch_mod is None:
            import torch as _torch  # type: ignore

            torch_mod = _torch
        if qwen_asr_cls is None:
            try:
                from qwen_asr import Qwen3ASRModel as _Qwen3ASRModel  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "未安装 qwen-asr：请先在「语音工具」或「环境设置」中一键安装 qwen-audio-venv。"
                ) from exc
            qwen_asr_cls = _Qwen3ASRModel

        device_order = _resolve_torch_device_order(dev_key, torch_mod)
        if dev_key == "auto" and device_order == ["cpu"]:
            emit_fn({
                "event": "warning",
                "message": "当前环境未检测到可用 GPU（CUDA/MPS），已使用 CPU 模式运行 Qwen3-ASR。",
            })

        last_exc: Optional[Exception] = None
        for idx, cand_dev in enumerate(device_order):
            try:
                emit_fn({"event": "progress", "message": f"正在加载本地 Qwen3-ASR 模型（{cand_dev}）..."})
                load_kwargs: Dict[str, Any] = {"device_map": cand_dev}
                dt = _torch_dtype(torch_mod, cand_dev)
                if dt is not None:
                    load_kwargs["dtype"] = dt
                model = qwen_asr_cls.from_pretrained(str(mpath), **load_kwargs)
                emit_fn({"event": "progress", "message": "正在转写音频..."})
                raw_out = model.transcribe(audio=wav_path, language=lang_arg)
                item = raw_out[0] if isinstance(raw_out, (list, tuple)) and raw_out else raw_out
                full_text = str(getattr(item, "text", "") or "").strip()
                detected_lang = str(getattr(item, "language", "") or (lang_arg or "")).strip()
                segments = _extract_segments(getattr(item, "segments", None) or getattr(item, "time_stamps", None))
                has_ts = len(segments) > 0 and any(s["end"] > s["start"] for s in segments)
                if has_ts:
                    for seg in segments:
                        emit_fn({"event": "segment", **seg})
                elif full_text:
                    seg_item = {"start": 0.0, "end": 0.0, "text": full_text}
                    segments = [seg_item]
                    emit_fn({"event": "segment", **seg_item})
                duration = max((s["end"] for s in segments), default=0.0) if has_ts else 0.0
                result = {
                    "event": "done",
                    "text": full_text,
                    "language": detected_lang,
                    "duration_sec": round(float(duration), 3),
                    "device_used": cand_dev,
                    "has_timestamps": has_ts,
                    "segments": segments,
                }
                emit_fn(result)
                return result
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(device_order):
                    emit_fn({
                        "event": "warning",
                        "message": f"{cand_dev.upper()} 模式加载或推理失败（{translate_runtime_error(exc)}），已自动回退到 CPU 模式。",
                    })
                    continue
                raise RuntimeError(translate_runtime_error(exc)) from exc
        raise RuntimeError(translate_runtime_error(last_exc or RuntimeError("未知 ASR 错误")))


def _load_stream_core():
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import asr_stream_core  # type: ignore

    return asr_stream_core


def run_asr_stream(
    backend: str,
    model_dir: str,
    language: str = "auto",
    device: str = "auto",
    vad_threshold: float = 0.012,
    partial_interval_ms: int = 1200,
    mlx_stt_loader: Optional[Callable[[str], Any]] = None,
    torch_mod: Optional[Any] = None,
    qwen_asr_cls: Optional[Any] = None,
    stdin_iter: Optional[Any] = None,
    emit_fn: Callable[[Dict[str, Any]], None] = emit,
) -> Dict[str, Any]:
    """常驻加载一次 Qwen3-ASR 模型（mlx / torch），直接对 16kHz Int16 PCM 分片做流式转写（不经 av）。"""
    backend_key = (backend or "").strip().lower()
    if backend_key not in ALLOWED_BACKENDS:
        raise ValueError(f"不支持的后端类型：{backend}")
    dev_key = (device or "auto").strip().lower()
    if dev_key not in ALLOWED_DEVICES:
        raise ValueError(f"不支持的计算设备：{device}")

    mpath = validate_model_dir(model_dir)
    lang_arg = _normalize_lang_arg(language)
    core = _load_stream_core()

    device_used = "mlx"
    model: Any = None
    if backend_key == "mlx":
        if mlx_stt_loader is None:
            try:
                from mlx_audio.stt import load as _mlx_stt_load  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "未安装 mlx-audio：请先在「语音工具」或「环境设置」中一键安装 mlx-audio-venv。"
                ) from exc
            mlx_stt_loader = _mlx_stt_load
        emit_fn({"event": "progress", "message": "正在加载本地 Qwen3-ASR 模型（MLX / Metal）..."})
        model = mlx_stt_loader(str(mpath))
        device_used = "mlx"

        def _transcribe_pcm(pcm_bytes: bytes) -> Tuple[str, str]:
            with core.write_pcm16_wav(pcm_bytes, sample_rate=core.SAMPLE_RATE) as wav_path:
                gen_kwargs: Dict[str, Any] = {}
                if lang_arg:
                    gen_kwargs["language"] = lang_arg
                raw_res = model.generate(wav_path, **gen_kwargs)
                text = str(getattr(raw_res, "text", "") or "").strip()
                detected = str(getattr(raw_res, "language", "") or (lang_arg or "")).strip()
                return text, detected
    else:
        if torch_mod is None:
            import torch as _torch  # type: ignore

            torch_mod = _torch
        if qwen_asr_cls is None:
            try:
                from qwen_asr import Qwen3ASRModel as _Qwen3ASRModel  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "未安装 qwen-asr：请先在「语音工具」或「环境设置」中一键安装 qwen-audio-venv。"
                ) from exc
            qwen_asr_cls = _Qwen3ASRModel

        device_order = _resolve_torch_device_order(dev_key, torch_mod)
        if dev_key == "auto" and device_order == ["cpu"]:
            emit_fn({
                "event": "warning",
                "message": "当前环境未检测到可用 GPU（CUDA/MPS），已使用 CPU 模式运行 Qwen3-ASR 实时转写。",
            })
        last_exc: Optional[Exception] = None
        for idx, cand_dev in enumerate(device_order):
            try:
                emit_fn({"event": "progress", "message": f"正在加载本地 Qwen3-ASR 模型（{cand_dev}）..."})
                load_kwargs: Dict[str, Any] = {"device_map": cand_dev}
                dt = _torch_dtype(torch_mod, cand_dev)
                if dt is not None:
                    load_kwargs["dtype"] = dt
                model = qwen_asr_cls.from_pretrained(str(mpath), **load_kwargs)
                device_used = cand_dev
                break
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(device_order):
                    emit_fn({
                        "event": "warning",
                        "message": f"{cand_dev.upper()} 模式加载失败（{translate_runtime_error(exc)}），已自动回退到 CPU 模式。",
                    })
                    continue
                raise RuntimeError(translate_runtime_error(exc)) from exc
        if model is None:
            raise RuntimeError(translate_runtime_error(last_exc or RuntimeError("未知 ASR 加载错误")))

        first_infer_done = False

        def _run_torch(pcm_bytes: bytes) -> Tuple[str, str]:
            with core.write_pcm16_wav(pcm_bytes, sample_rate=core.SAMPLE_RATE) as wav_path:
                raw_out = model.transcribe(audio=wav_path, language=lang_arg)
                item = raw_out[0] if isinstance(raw_out, (list, tuple)) and raw_out else raw_out
                text = str(getattr(item, "text", "") or "").strip()
                detected = str(getattr(item, "language", "") or (lang_arg or "")).strip()
                return text, detected

        def _transcribe_pcm(pcm_bytes: bytes) -> Tuple[str, str]:
            nonlocal model, device_used, first_infer_done
            try:
                res = _run_torch(pcm_bytes)
                first_infer_done = True
                return res
            except Exception as exc:
                if not first_infer_done and dev_key == "auto" and device_used != "cpu":
                    emit_fn({
                        "event": "warning",
                        "message": f"{device_used.upper()} 首次推理失败（{translate_runtime_error(exc)}），已自动回退到 CPU 模式继续实时转写。",
                    })
                    load_kwargs: Dict[str, Any] = {"device_map": "cpu"}
                    dt = _torch_dtype(torch_mod, "cpu")
                    if dt is not None:
                        load_kwargs["dtype"] = dt
                    model = qwen_asr_cls.from_pretrained(str(mpath), **load_kwargs)
                    device_used = "cpu"
                    res = _run_torch(pcm_bytes)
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


def _collect_mlx_tts_output(raw_res: Any) -> Tuple[Any, int]:
    items = list(raw_res) if hasattr(raw_res, "__iter__") and not isinstance(raw_res, (bytes, str, dict)) else [raw_res]
    chunks: List[Any] = []
    sr = DEFAULT_SAMPLE_RATE
    for item in items:
        audio = getattr(item, "audio", None)
        if audio is not None and len(audio) > 0:
            chunks.append(audio)
        item_sr = getattr(item, "sample_rate", None)
        if item_sr:
            try:
                sr = int(item_sr)
            except (TypeError, ValueError):
                pass
    return _merge_audio_chunks(chunks), sr


def run_tts(
    backend: str,
    model_dir: str,
    text: str,
    output_path: str,
    language: str = "Chinese",
    variant: str = "custom_voice",
    speaker: str = "",
    instruct: str = "",
    ref_audio: str = "",
    ref_text: str = "",
    device: str = "auto",
    mlx_tts_loader: Optional[Callable[[str], Any]] = None,
    torch_mod: Optional[Any] = None,
    qwen_tts_cls: Optional[Any] = None,
    soundfile_mod: Optional[Any] = None,
    emit_fn: Callable[[Dict[str, Any]], None] = emit,
) -> Dict[str, Any]:
    """执行 Qwen3-TTS 本地模型合成（支持 custom_voice / voice_design / base 三种变体）。"""
    backend_key = (backend or "").strip().lower()
    if backend_key not in ALLOWED_BACKENDS:
        raise ValueError(f"不支持的后端类型：{backend}")
    dev_key = (device or "auto").strip().lower()
    if dev_key not in ALLOWED_DEVICES:
        raise ValueError(f"不支持的计算设备：{device}")
    variant_key = (variant or "").strip().lower()
    if variant_key not in ALLOWED_TTS_VARIANTS:
        raise ValueError(f"不支持的 Qwen3-TTS 变体：{variant}")

    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("合成文本不能为空。")
    if len(cleaned_text) > MAX_TEXT_CHARS:
        raise ValueError(f"单次合成文本不能超过 {MAX_TEXT_CHARS} 字符，请拆分后重试。")

    mpath = validate_model_dir(model_dir)
    out_raw = (output_path or "").strip()
    if not out_raw:
        raise ValueError("输出 WAV 路径不能为空。")
    out_file = Path(out_raw)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    cleaned_speaker = (speaker or "").strip()
    cleaned_instruct = (instruct or "").strip()
    cleaned_ref_text = (ref_text or "").strip()
    validated_ref: Optional[Path] = None

    if variant_key == "custom_voice":
        if not cleaned_speaker:
            raise ValueError("CustomVoice 模式请选择或输入音色（speaker）。")
    elif variant_key == "voice_design":
        if not cleaned_instruct:
            raise ValueError("VoiceDesign 模式必须填写音色描述（instruct）。")
    elif variant_key == "base":
        validated_ref = validate_audio_file(ref_audio, MAX_REF_AUDIO_BYTES, label="参考音频")

    if soundfile_mod is None:
        try:
            import soundfile as sf  # type: ignore
        except ImportError as exc:
            raise RuntimeError("未安装 soundfile，请修复语音环境后重试。") from exc
        soundfile_mod = sf

    lang_arg = _normalize_lang_arg(language) or "Auto"

    def _write_wav_and_emit(merged: Any, sr: int, dev_used: str) -> Dict[str, Any]:
        total_samples = len(merged)
        try:
            soundfile_mod.write(str(out_file), merged, sr)
        except Exception:
            if out_file.exists():
                try:
                    out_file.unlink()
                except OSError:
                    pass
            raise
        duration_sec = round(float(total_samples) / float(sr), 6) if sr > 0 else 0.0
        result = {
            "event": "done",
            "output_path": str(out_file),
            "sample_rate": int(sr),
            "duration_sec": duration_sec,
            "samples": total_samples,
            "device_used": dev_used,
        }
        emit_fn(result)
        return result

    if variant_key == "base" and not cleaned_ref_text:
        emit_fn({
            "event": "warning",
            "message": "未填写参考文本，已使用仅音色向量模式；补充参考音频逐字稿可提升克隆相似度。",
        })

    if backend_key == "mlx":
        if mlx_tts_loader is None:
            try:
                from mlx_audio.tts.utils import load_model as _mlx_tts_load  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "未安装 mlx-audio：请先在「语音工具」或「环境设置」中一键安装 mlx-audio-venv。"
                ) from exc
            mlx_tts_loader = _mlx_tts_load

        emit_fn({"event": "progress", "message": "正在加载本地 Qwen3-TTS 模型（MLX / Metal）..."})
        model = mlx_tts_loader(str(mpath))
        emit_fn({"event": "progress", "message": "正在合成语音..."})

        try:
            if variant_key == "custom_voice":
                raw = model.generate_custom_voice(
                    text=cleaned_text,
                    speaker=cleaned_speaker,
                    language=lang_arg,
                    instruct=cleaned_instruct or None,
                )
                merged, sr = _collect_mlx_tts_output(raw)
            elif variant_key == "voice_design":
                raw = model.generate_voice_design(
                    text=cleaned_text,
                    language=lang_arg,
                    instruct=cleaned_instruct,
                )
                merged, sr = _collect_mlx_tts_output(raw)
            else:
                assert validated_ref is not None
                with prepared_audio_wav(str(validated_ref), target_sr=24000) as ref_wav:
                    gen_kwargs: Dict[str, Any] = {"text": cleaned_text, "ref_audio": ref_wav}
                    if cleaned_ref_text:
                        gen_kwargs["ref_text"] = cleaned_ref_text
                    raw = model.generate(**gen_kwargs)
                    # 必须在临时参考 WAV 清理前消费完惰性生成器
                    merged, sr = _collect_mlx_tts_output(raw)
        except Exception as exc:
            raise RuntimeError(translate_runtime_error(exc)) from exc
        return _write_wav_and_emit(merged, sr, "mlx")

    # torch (qwen-tts) 分支
    if torch_mod is None:
        import torch as _torch  # type: ignore

        torch_mod = _torch
    if qwen_tts_cls is None:
        try:
            from qwen_tts import Qwen3TTSModel as _Qwen3TTSModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "未安装 qwen-tts：请先在「语音工具」或「环境设置」中一键安装 qwen-audio-venv。"
            ) from exc
        qwen_tts_cls = _Qwen3TTSModel

    device_order = _resolve_torch_device_order(dev_key, torch_mod)
    if dev_key == "auto" and device_order == ["cpu"]:
        emit_fn({
            "event": "warning",
            "message": "当前环境未检测到可用 GPU（CUDA/MPS），已使用 CPU 模式运行 Qwen3-TTS。",
        })

    last_exc: Optional[Exception] = None
    synth_wav: Any = None
    synth_sr = DEFAULT_SAMPLE_RATE
    used_dev = ""
    for idx, cand_dev in enumerate(device_order):
        try:
            dev_map = "cuda:0" if cand_dev == "cuda" else cand_dev
            load_kwargs: Dict[str, Any] = {"device_map": dev_map}
            dt = _torch_dtype(torch_mod, cand_dev)
            if dt is not None:
                load_kwargs["dtype"] = dt
            emit_fn({"event": "progress", "message": f"正在加载本地 Qwen3-TTS 模型（{cand_dev}）..."})
            model = qwen_tts_cls.from_pretrained(str(mpath), **load_kwargs)
            emit_fn({"event": "progress", "message": "正在合成语音..."})

            if variant_key == "custom_voice":
                wavs, sr = model.generate_custom_voice(
                    text=cleaned_text,
                    language=lang_arg,
                    speaker=cleaned_speaker,
                    instruct=cleaned_instruct or None,
                )
            elif variant_key == "voice_design":
                wavs, sr = model.generate_voice_design(
                    text=cleaned_text,
                    language=lang_arg,
                    instruct=cleaned_instruct,
                )
            else:
                assert validated_ref is not None
                with prepared_audio_wav(str(validated_ref), target_sr=24000) as ref_wav:
                    wavs, sr = model.generate_voice_clone(
                        text=cleaned_text,
                        language=lang_arg,
                        ref_audio=ref_wav,
                        ref_text=cleaned_ref_text or None,
                        x_vector_only_mode=not bool(cleaned_ref_text),
                    )
            if not wavs:
                raise RuntimeError("模型未生成任何音频数据。")
            synth_wav = wavs[0]
            synth_sr = int(sr or DEFAULT_SAMPLE_RATE)
            used_dev = cand_dev
            break
        except Exception as exc:
            last_exc = exc
            if idx + 1 < len(device_order):
                emit_fn({
                    "event": "warning",
                    "message": f"{cand_dev.upper()} 模式加载或合成失败（{translate_runtime_error(exc)}），已自动回退到 CPU 模式。",
                })
                continue
            raise RuntimeError(translate_runtime_error(exc)) from exc
    if not used_dev:
        raise RuntimeError(translate_runtime_error(last_exc or RuntimeError("未知 TTS 错误")))
    return _write_wav_and_emit(synth_wav, synth_sr, used_dev)


def cmd_probe(backend: str) -> None:
    backend_key = (backend or "").strip().lower()
    if backend_key == "mlx":
        ma_ver = _pkg_version("mlx-audio")
        emit({
            "event": "probe",
            "backend": "mlx",
            "mlx_audio": bool(ma_ver),
            "mlx_audio_version": ma_ver,
            "soundfile": bool(_pkg_version("soundfile")),
            "av": bool(_pkg_version("av")),
        })
        return
    if backend_key == "torch":
        emit({
            "event": "probe",
            "backend": "torch",
            "qwen_asr": bool(_pkg_version("qwen-asr")),
            "qwen_tts": bool(_pkg_version("qwen-tts")),
            "av": bool(_pkg_version("av")),
            "transformers_version": _pkg_version("transformers"),
        })
        return
    fail(f"不支持的 probe backend：{backend}", code=2)


def main(argv: Optional[List[str]] = None) -> None:
    global _REAL_STDOUT
    _REAL_STDOUT = sys.stdout
    sys.stdout = sys.stderr

    parser = _JsonArgumentParser(description="TuneDesk Qwen Audio Helper")
    sub = parser.add_subparsers(dest="command")

    p_probe = sub.add_parser("probe")
    p_probe.add_argument("--backend", required=True, choices=["mlx", "torch"])

    p_asr = sub.add_parser("asr")
    p_asr.add_argument("--backend", required=True, choices=["mlx", "torch"])
    p_asr.add_argument("--model-dir", required=True)
    p_asr.add_argument("--audio", required=True)
    p_asr.add_argument("--language", default="auto")
    p_asr.add_argument("--device", default="auto")

    p_stream = sub.add_parser("stream")
    p_stream.add_argument("--backend", required=True, choices=["mlx", "torch"])
    p_stream.add_argument("--model-dir", required=True)
    p_stream.add_argument("--language", default="auto")
    p_stream.add_argument("--device", default="auto")
    p_stream.add_argument("--vad-threshold", type=float, default=0.012)
    p_stream.add_argument("--partial-interval-ms", type=int, default=1200)

    p_tts = sub.add_parser("tts")
    p_tts.add_argument("--backend", required=True, choices=["mlx", "torch"])
    p_tts.add_argument("--model-dir", required=True)
    p_tts.add_argument("--text", required=True)
    p_tts.add_argument("--output", required=True)
    p_tts.add_argument("--language", default="Chinese")
    p_tts.add_argument("--variant", required=True, choices=["custom_voice", "voice_design", "base"])
    p_tts.add_argument("--speaker", default="")
    p_tts.add_argument("--instruct", default="")
    p_tts.add_argument("--ref-audio", default="")
    p_tts.add_argument("--ref-text", default="")
    p_tts.add_argument("--device", default="auto")

    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            cmd_probe(args.backend)
            return
        if args.command == "asr":
            run_asr(
                backend=args.backend,
                model_dir=args.model_dir,
                audio_path=args.audio,
                language=args.language,
                device=args.device,
            )
            return
        if args.command == "stream":
            run_asr_stream(
                backend=args.backend,
                model_dir=args.model_dir,
                language=args.language,
                device=args.device,
                vad_threshold=args.vad_threshold,
                partial_interval_ms=args.partial_interval_ms,
            )
            return
        if args.command == "tts":
            run_tts(
                backend=args.backend,
                model_dir=args.model_dir,
                text=args.text,
                output_path=args.output,
                language=args.language,
                variant=args.variant,
                speaker=args.speaker,
                instruct=args.instruct,
                ref_audio=args.ref_audio,
                ref_text=args.ref_text,
                device=args.device,
            )
            return
        fail("缺少子命令：仅支持 probe / asr / stream / tts。", code=2)
    except Exception as exc:
        fail(translate_runtime_error(exc))


if __name__ == "__main__":
    main()
