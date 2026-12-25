#!/usr/bin/env python3
"""本地文字转语音（TTS）辅助脚本：基于 Kokoro（中英文）实现环境探测与 WAV 合成。

所有结构化结果以单行 JSON 写入原始 stdout，第三方库输出统一重定向到 stderr。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["NO_COLOR"] = "1"
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ALLOWED_LANGS = {"z", "a", "b"}
MAX_TEXT_CHARS = 5000
MIN_SPEED = 0.7
MAX_SPEED = 1.5
SAMPLE_RATE = 24000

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


def find_espeak_ng() -> str:
    """探测系统 espeak-ng 可执行文件路径。"""
    found = shutil.which("espeak-ng")
    if found:
        return found
    if sys.platform == "win32":
        candidates = []
        for env_key in ("ProgramFiles", "ProgramFiles(x86)"):
            base = os.environ.get(env_key, "").strip()
            if base:
                candidates.append(os.path.join(base, "eSpeak NG", "espeak-ng.exe"))
        if not candidates:
            candidates = [
                r"C:\Program Files\eSpeak NG\espeak-ng.exe",
                r"C:\Program Files (x86)\eSpeak NG\espeak-ng.exe",
            ]
    else:
        candidates = ["/opt/homebrew/bin/espeak-ng", "/usr/local/bin/espeak-ng"]
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return ""


def ensure_espeak_ng() -> str:
    """校验 espeak-ng 已安装并注入 PATH/PHONEMIZER_ESPEAK_PATH，否则抛出包含平台安装指引的中文异常。"""
    path = find_espeak_ng()
    if path:
        espeak_dir = os.path.dirname(os.path.abspath(path))
        cur_path = os.environ.get("PATH", "")
        parts = cur_path.split(os.pathsep) if cur_path else []
        if espeak_dir and espeak_dir not in parts:
            os.environ["PATH"] = espeak_dir + (os.pathsep + cur_path if cur_path else "")
        os.environ.setdefault("PHONEMIZER_ESPEAK_PATH", path)
        return path
    if sys.platform == "darwin":
        raise RuntimeError(
            "未检测到系统依赖 espeak-ng，Kokoro 语音合成需要它进行音素转换。"
            "请在终端执行 `brew install espeak-ng` 安装后，点击「重新检测」再试。"
        )
    if sys.platform == "win32":
        raise RuntimeError(
            "未检测到系统依赖 espeak-ng，Kokoro 语音合成需要它进行音素转换。"
            "请前往 espeak-ng 官方 GitHub Releases 下载并安装 Windows .msi 安装包，重启应用后再试。"
        )
    raise RuntimeError(
        "未检测到系统依赖 espeak-ng，Kokoro 语音合成需要它进行音素转换。请使用系统包管理器安装 espeak-ng 后重试。"
    )


def validate_tts_args(text: str, voice: str, lang: str, speed: float) -> str:
    """校验 TTS 输入文本、语言代码（仅 z/a/b）与语速范围（0.7..1.5）。"""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("合成文本不能为空。")
    if len(cleaned) > MAX_TEXT_CHARS:
        raise ValueError(f"单次合成文本不能超过 {MAX_TEXT_CHARS} 字符，请拆分后重试。")
    lang_key = (lang or "").strip().lower()
    if lang_key not in ALLOWED_LANGS:
        raise ValueError(
            f"暂不支持语言代码 {lang!r}：首版仅支持 z（中文）、a（美式英语）、b（英式英语）。"
        )
    if not (voice or "").strip():
        raise ValueError("音色 ID 不能为空。")
    if math.isnan(speed) or math.isinf(speed) or speed < MIN_SPEED or speed > MAX_SPEED:
        raise ValueError(f"语速超出允许范围：请设置在 {MIN_SPEED} 到 {MAX_SPEED} 之间。")
    return cleaned


def _merge_audio_chunks(chunks: List[Any]) -> Any:
    if not chunks:
        raise RuntimeError("模型未生成任何音频数据。")
    # 优先使用 numpy（kokoro 运行环境自带）；测试桩环境下退化为纯 Python list
    try:
        import numpy as np  # type: ignore

        arrays = [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks]
        return np.concatenate(arrays)
    except Exception:
        merged: List[float] = []
        for chunk in chunks:
            if hasattr(chunk, "tolist"):
                merged.extend(float(x) for x in chunk.tolist())
            else:
                merged.extend(float(x) for x in chunk)
        return merged


def run_synthesize(
    text: str,
    voice: str,
    lang: str,
    speed: float,
    output_path: str,
    cache_dir: str = "",
    pipeline_cls: Optional[Any] = None,
    soundfile_mod: Optional[Any] = None,
    emit_fn: Callable[[Dict[str, Any]], None] = emit,
) -> Dict[str, Any]:
    """执行 Kokoro 文本转语音并写入 24kHz 单声道 WAV 文件。"""
    cleaned_text = validate_tts_args(text, voice, lang, speed)
    ensure_espeak_ng()

    out_raw = (output_path or "").strip()
    if not out_raw:
        raise ValueError("输出 WAV 路径不能为空。")
    out_file = Path(out_raw)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if cache_dir.strip():
        resolved_cache = cache_dir.strip()
        os.makedirs(resolved_cache, exist_ok=True)
        os.environ["HF_HOME"] = resolved_cache
        os.environ["HF_HUB_CACHE"] = os.path.join(resolved_cache, "hub")

    if pipeline_cls is None:
        try:
            from kokoro import KPipeline  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "未安装 kokoro：请先在「语音工具」或「环境设置」中一键安装语音合成环境。"
            ) from exc
        pipeline_cls = KPipeline

    if soundfile_mod is None:
        try:
            import soundfile as sf  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "未安装 soundfile：请重新安装语音合成环境后重试。"
            ) from exc
        soundfile_mod = sf

    lang_key = lang.strip().lower()
    emit_fn({"event": "progress", "message": "正在加载 Kokoro 语音模型，首次使用将自动下载权重..."})
    pipeline = pipeline_cls(lang_code=lang_key)

    emit_fn({"event": "progress", "message": "正在合成语音..."})
    chunks: List[Any] = []
    for _gs, _ps, audio in pipeline(cleaned_text, voice=voice.strip(), speed=float(speed)):
        if audio is not None and len(audio) > 0:
            chunks.append(audio)

    merged = _merge_audio_chunks(chunks)
    total_samples = len(merged)
    try:
        soundfile_mod.write(str(out_file), merged, SAMPLE_RATE)
    except Exception:
        if out_file.exists():
            try:
                out_file.unlink()
            except OSError:
                pass
        raise

    duration_sec = round(float(total_samples) / float(SAMPLE_RATE), 6)
    result = {
        "event": "done",
        "output_path": str(out_file),
        "sample_rate": SAMPLE_RATE,
        "duration_sec": duration_sec,
        "samples": total_samples,
    }
    emit_fn(result)
    return result


def cmd_probe() -> None:
    has_kokoro = importlib.util.find_spec("kokoro") is not None
    has_sf = importlib.util.find_spec("soundfile") is not None
    espeak_path = find_espeak_ng()
    emit({
        "event": "probe",
        "kokoro": has_kokoro,
        "soundfile": has_sf,
        "espeak_found": bool(espeak_path),
        "espeak_path": espeak_path,
    })


def main(argv: Optional[List[str]] = None) -> None:
    global _REAL_STDOUT
    _REAL_STDOUT = sys.stdout
    sys.stdout = sys.stderr

    parser = _JsonArgumentParser(description="TuneDesk TTS Helper")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("probe")

    syn = sub.add_parser("synthesize")
    syn.add_argument("--text", required=True)
    syn.add_argument("--voice", default="zf_xiaobei")
    syn.add_argument("--lang", default="z")
    syn.add_argument("--speed", type=float, default=1.0)
    syn.add_argument("--output", required=True)
    syn.add_argument("--cache-dir", default="")

    args = parser.parse_args(argv)
    if args.command == "probe":
        cmd_probe()
        return
    if args.command == "synthesize":
        try:
            run_synthesize(
                text=args.text,
                voice=args.voice,
                lang=args.lang,
                speed=args.speed,
                output_path=args.output,
                cache_dir=args.cache_dir,
            )
        except Exception as exc:
            fail(str(exc))
        return
    fail("缺少子命令：仅支持 probe / synthesize。", code=2)


if __name__ == "__main__":
    main()
