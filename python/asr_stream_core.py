"""TuneDesk 实时流式 ASR 共享核心（纯标准库）：能量 VAD、单槽背压合并与临时 WAV 管理。"""

from __future__ import annotations

import array
import base64
import binascii
import collections
import contextlib
import json
import math
import os
import sys
import tempfile
import threading
import time
import wave
from typing import Any, Callable, Deque, Dict, Iterable, Iterator, List, Optional, Tuple

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
MAX_PCM_CHUNK_BYTES = 128 * 1024
MAX_FINALIZE_QUEUE = 8
DEFAULT_RMS_THRESHOLD = 0.012
DEFAULT_MIN_SPEECH_MS = 250
DEFAULT_SILENCE_FINALIZE_MS = 900
DEFAULT_MAX_UTTERANCE_S = 15.0
DEFAULT_PREROLL_MS = 250

_WARNING_THROTTLE_S = 2.0
_Utterance = Tuple[bytes, float, float]


def calc_pcm16_rms(pcm_bytes: bytes) -> float:
    """计算小端 s16le 单声道 PCM 的归一化 RMS 能量（0.0..1.0）。"""
    if not pcm_bytes:
        return 0.0
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable])
    if sys.byteorder != "little":
        samples.byteswap()
    n = len(samples)
    if n == 0:
        return 0.0
    sq_sum = 0.0
    for s in samples:
        norm = s / 32768.0
        sq_sum += norm * norm
    rms = math.sqrt(sq_sum / n)
    return min(1.0, rms)


@contextlib.contextmanager
def write_pcm16_wav(pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> Iterator[str]:
    """将单声道 s16le PCM 写入临时 WAV 文件，并在退出上下文（含异常）时删除。"""
    fd, tmp_path = tempfile.mkstemp(prefix="tunedesk-stream-", suffix=".wav")
    os.close(fd)
    try:
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(BYTES_PER_SAMPLE)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm_bytes)
        yield tmp_path
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def _decode_audio_frame(raw_line: str) -> Tuple[Optional[str], Optional[bytes], Optional[str]]:
    """解析 stdin JSONL 命令，返回 (cmd, pcm_bytes, error_msg)。"""
    line = raw_line.strip()
    if not line:
        return ("noop", None, None)
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        return (None, None, f"忽略非法 JSON 控制帧：{exc.msg}")
    if not isinstance(obj, dict):
        return (None, None, "忽略非法控制帧：消息体必须为 JSON 对象。")

    cmd = str(obj.get("cmd", "")).strip().lower()
    if cmd == "stop":
        return ("stop", None, None)
    if cmd != "audio":
        return (None, None, f"忽略未知流式命令：{cmd or '(空)'}")

    sr = obj.get("sample_rate")
    if isinstance(sr, bool) or sr != SAMPLE_RATE:
        return (None, None, f"忽略采样率不合法的音频帧（仅支持 {SAMPLE_RATE} Hz，收到 {sr}）。")

    b64 = obj.get("pcm_b64")
    if not isinstance(b64, str) or not b64.strip():
        return (None, None, "忽略空的音频帧（pcm_b64 缺失）。")
    try:
        pcm = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        return (None, None, "忽略损坏的 base64 音频帧。")
    if not pcm:
        return (None, None, "忽略解码后为空的音频帧。")
    if len(pcm) % 2 != 0:
        return (None, None, "忽略奇数字节的 PCM16 音频帧。")
    if len(pcm) > MAX_PCM_CHUNK_BYTES:
        return (None, None, f"忽略超过 {MAX_PCM_CHUNK_BYTES} 字节上限的音频帧（收到 {len(pcm)} 字节）。")
    return ("audio", pcm, None)


def run_stream_loop(
    stdin_iter: Iterable[str],
    transcribe_fn: Callable[[bytes], Tuple[str, str]],
    emit_fn: Callable[[Dict[str, Any]], None],
    *,
    device_used: str = "cpu",
    device_used_fn: Optional[Callable[[], str]] = None,
    partial_interval_ms: int = 800,
    rms_threshold: float = DEFAULT_RMS_THRESHOLD,
    min_speech_ms: int = DEFAULT_MIN_SPEECH_MS,
    silence_finalize_ms: int = DEFAULT_SILENCE_FINALIZE_MS,
    max_utterance_s: float = DEFAULT_MAX_UTTERANCE_S,
    preroll_ms: int = DEFAULT_PREROLL_MS,
    max_finalize_queue: int = MAX_FINALIZE_QUEUE,
) -> Dict[str, Any]:
    """运行双线程流式 VAD 调度循环：单槽合并 partial 草稿，有界队列优先定稿 segment。"""
    min_speech_samples = max(1, int(SAMPLE_RATE * min_speech_ms / 1000))
    silence_finalize_samples = max(1, int(SAMPLE_RATE * silence_finalize_ms / 1000))
    partial_interval_samples = max(1, int(SAMPLE_RATE * partial_interval_ms / 1000))
    max_utt_samples = max(min_speech_samples, int(SAMPLE_RATE * max_utterance_s))
    max_preroll_bytes = max(0, int(SAMPLE_RATE * preroll_ms / 1000)) * BYTES_PER_SAMPLE
    queue_limit = max(1, int(max_finalize_queue))

    emit_lock = threading.Lock()
    warn_lock = threading.Lock()
    warn_times: Dict[str, float] = {}
    stats_lock = threading.Lock()

    def safe_emit(payload: Dict[str, Any]) -> None:
        with emit_lock:
            emit_fn(payload)

    def emit_throttled_warning(key: str, message: str) -> None:
        now = time.monotonic()
        with warn_lock:
            last = warn_times.get(key)
            if last is not None and now - last < _WARNING_THROTTLE_S:
                return
            warn_times[key] = now
        safe_emit({"event": "warning", "message": message})

    cond = threading.Condition()
    finalize_queue: Deque[_Utterance] = collections.deque()
    latest_partial: Optional[_Utterance] = None
    stopping = False

    def enqueue_finalize(item: _Utterance) -> None:
        nonlocal latest_partial
        dropped = False
        with cond:
            latest_partial = None
            if len(finalize_queue) >= queue_limit:
                finalize_queue.popleft()
                dropped = True
            finalize_queue.append(item)
            cond.notify()
        if dropped:
            emit_throttled_warning("queue_full", "实时转写队列已满，已丢弃最旧未处理语句以防止内存积压。")

    def set_partial(item: _Utterance) -> None:
        nonlocal latest_partial
        with cond:
            if stopping:
                return
            latest_partial = item
            cond.notify()

    total_samples = 0

    def reader() -> None:
        nonlocal stopping, total_samples
        preroll_buf = bytearray()
        utterance_buf = bytearray()
        in_speech = False
        utt_start_sample = 0
        speech_samples = 0
        trailing_silence_samples = 0
        samples_since_partial = 0

        def flush_current() -> None:
            nonlocal in_speech, speech_samples, trailing_silence_samples, samples_since_partial
            if in_speech and speech_samples >= min_speech_samples and utterance_buf:
                start_sec = max(0.0, utt_start_sample / SAMPLE_RATE)
                end_sec = max(start_sec, (utt_start_sample + len(utterance_buf) // BYTES_PER_SAMPLE) / SAMPLE_RATE)
                enqueue_finalize((bytes(utterance_buf), round(start_sec, 3), round(end_sec, 3)))
            in_speech = False
            utterance_buf.clear()
            preroll_buf.clear()
            speech_samples = 0
            trailing_silence_samples = 0
            samples_since_partial = 0

        try:
            for raw_line in stdin_iter:
                cmd, pcm, err_msg = _decode_audio_frame(raw_line)
                if err_msg:
                    warn_key = "invalid:" + err_msg.split("（", 1)[0].split("：", 1)[0]
                    emit_throttled_warning(warn_key, err_msg)
                    continue
                if cmd == "noop":
                    continue
                if cmd == "stop":
                    break

                assert pcm is not None
                n_samples = len(pcm) // BYTES_PER_SAMPLE
                with stats_lock:
                    chunk_start = total_samples
                    total_samples += n_samples
                is_speech = calc_pcm16_rms(pcm) >= rms_threshold

                if not in_speech:
                    if is_speech:
                        in_speech = True
                        preroll_samples = len(preroll_buf) // BYTES_PER_SAMPLE
                        utt_start_sample = max(0, chunk_start - preroll_samples)
                        utterance_buf = bytearray(preroll_buf)
                        preroll_buf.clear()
                        utterance_buf.extend(pcm)
                        speech_samples = n_samples
                        trailing_silence_samples = 0
                        samples_since_partial = n_samples
                    elif max_preroll_bytes > 0:
                        preroll_buf.extend(pcm)
                        if len(preroll_buf) > max_preroll_bytes:
                            del preroll_buf[: len(preroll_buf) - max_preroll_bytes]
                        continue
                    else:
                        continue
                else:
                    utterance_buf.extend(pcm)
                    if is_speech:
                        speech_samples += n_samples
                        trailing_silence_samples = 0
                    else:
                        trailing_silence_samples += n_samples
                    samples_since_partial += n_samples

                utt_samples = len(utterance_buf) // BYTES_PER_SAMPLE
                if utt_samples >= max_utt_samples or trailing_silence_samples >= silence_finalize_samples:
                    flush_current()
                elif samples_since_partial >= partial_interval_samples and speech_samples >= min_speech_samples:
                    start_sec = max(0.0, utt_start_sample / SAMPLE_RATE)
                    end_sec = max(start_sec, (utt_start_sample + utt_samples) / SAMPLE_RATE)
                    set_partial((bytes(utterance_buf), round(start_sec, 3), round(end_sec, 3)))
                    samples_since_partial = 0
        finally:
            flush_current()
            with cond:
                stopping = True
                cond.notify()

    reader_thread = threading.Thread(target=reader, name="asr-stream-reader", daemon=True)
    reader_thread.start()

    segments: List[Dict[str, Any]] = []
    text_parts: List[str] = []
    detected_lang = ""
    last_partial_text = ""

    while True:
        task_kind = ""
        task_item: Optional[_Utterance] = None

        with cond:
            while not finalize_queue and latest_partial is None and not stopping:
                cond.wait(timeout=0.5)
            if finalize_queue:
                task_kind = "final"
                task_item = finalize_queue.popleft()
            elif latest_partial is not None and not stopping:
                task_kind = "partial"
                task_item = latest_partial
                latest_partial = None
            elif stopping:
                break

        assert task_item is not None
        pcm_bytes, start_sec, end_sec = task_item
        try:
            text, lang = transcribe_fn(pcm_bytes)
        except Exception as exc:
            if task_kind == "partial":
                emit_throttled_warning("partial_error", f"实时草稿推理异常，已跳过当前帧：{exc}")
            else:
                safe_emit({"event": "warning", "message": f"单句定稿推理异常，已跳过该句：{exc}"})
                last_partial_text = ""
            continue

        cleaned = (text or "").strip()
        if lang and not detected_lang:
            detected_lang = str(lang).strip()

        if task_kind == "final":
            last_partial_text = ""
            if cleaned:
                seg = {"start": start_sec, "end": end_sec, "text": cleaned}
                segments.append(seg)
                text_parts.append(cleaned)
                safe_emit({"event": "segment", **seg})
        else:
            if cleaned and cleaned != last_partial_text:
                last_partial_text = cleaned
                safe_emit({"event": "partial", "start": start_sec, "end": end_sec, "text": cleaned})

    reader_thread.join(timeout=2.0)
    with stats_lock:
        duration_sec = round(total_samples / SAMPLE_RATE, 3)
    result = {
        "event": "done",
        "text": " ".join(text_parts).strip(),
        "language": detected_lang,
        "duration_sec": duration_sec,
        "device_used": device_used_fn() if device_used_fn is not None else device_used,
        "has_timestamps": True,
        "segments": segments,
    }
    safe_emit(result)
    return result
