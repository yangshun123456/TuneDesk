#!/usr/bin/env python3
"""Hugging Face Hub 辅助脚本：搜索、元信息查询与带节流进度的模型下载。

所有输出以单行 JSON 写入 stdout（event: progress | done | error），
第三方库产生的杂项打印统一重定向到 stderr。
"""

import argparse
import itertools
import json
import os
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional

# 必须在导入 huggingface_hub 之前关闭遥测，并默认禁用 Xet 协议以改善国内镜像大文件下载稳定性
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

_REAL_STDOUT = sys.stdout
_EMIT_LOCK = threading.Lock()
_TQDM_LOCK = threading.RLock()


def emit(payload: Dict[str, Any]) -> None:
    """向原始 stdout 原子输出一行 JSON 事件。"""
    line = json.dumps(payload, ensure_ascii=False)
    with _EMIT_LOCK:
        _REAL_STDOUT.write(line + "\n")
        _REAL_STDOUT.flush()


def read_hf_config() -> tuple[Optional[str], Optional[str]]:
    endpoint = (os.environ.get("HF_ENDPOINT") or "").strip() or None
    token = (os.environ.get("HF_TOKEN") or "").strip() or None
    return endpoint, token


def import_hf_hub():
    try:
        from huggingface_hub import HfApi, snapshot_download  # type: ignore
    except ImportError:
        emit(
            {
                "event": "error",
                "message": "未安装 huggingface_hub：请先在「环境设置」中安装或修复 MLX 运行环境。",
            }
        )
        sys.exit(1)
    return HfApi, snapshot_download


class ProgressReporter:
    """线程安全的字节进度节流器（按文件 key 去重取最大值，避免重试/续传重复累加）。"""

    def __init__(self, expected_total: int = 0, interval: float = 0.3) -> None:
        self._lock = threading.Lock()
        self._interval = interval
        self._expected_total = max(0, int(expected_total or 0))
        self._bar_seq = 0
        self._bar_totals: Dict[str, int] = {}
        self._bar_bytes: Dict[str, int] = {}
        self._legacy_total = 0
        self._legacy_downloaded = 0
        self._start_time = time.monotonic()
        self._last_emit = 0.0
        self._last_downloaded = 0
        self._last_speed_time = self._start_time

    def next_anon_key(self) -> str:
        with self._lock:
            self._bar_seq += 1
            return f"__anon_{self._bar_seq}"

    def add_total(self, total: int) -> None:
        if total and total > 0:
            with self._lock:
                self._legacy_total += int(total)

    def add_bytes(self, delta: int) -> None:
        if not delta:
            return
        payload = None
        now = time.monotonic()
        with self._lock:
            self._legacy_downloaded = max(0, self._legacy_downloaded + int(delta))
            if self._last_emit == 0.0 or (now - self._last_emit) >= self._interval:
                payload = self._build_payload_locked(now)
        if payload is not None:
            emit(payload)

    def update_bar(self, key: str, current_n: int, bar_total: Optional[int] = None) -> None:
        payload = None
        now = time.monotonic()
        with self._lock:
            if bar_total is not None and int(bar_total) > 0:
                self._bar_totals[key] = max(self._bar_totals.get(key, 0), int(bar_total))
            known_total = self._bar_totals.get(key, 0)
            clamped = max(0, int(current_n))
            if known_total > 0 and clamped > known_total:
                clamped = known_total
            prev = self._bar_bytes.get(key, 0)
            if clamped > prev:
                self._bar_bytes[key] = clamped
            if self._last_emit == 0.0 or (now - self._last_emit) >= self._interval:
                payload = self._build_payload_locked(now)
        if payload is not None:
            emit(payload)

    def rename_bar(self, old_key: str, new_key: str) -> None:
        if not old_key or not new_key or old_key == new_key:
            return
        with self._lock:
            old_total = self._bar_totals.pop(old_key, 0)
            if old_total > 0:
                self._bar_totals[new_key] = max(self._bar_totals.get(new_key, 0), old_total)
            old_bytes = self._bar_bytes.pop(old_key, 0)
            if old_bytes > 0:
                self._bar_bytes[new_key] = max(self._bar_bytes.get(new_key, 0), old_bytes)

    def flush(self) -> None:
        now = time.monotonic()
        with self._lock:
            payload = self._build_payload_locked(now)
        emit(payload)

    def _build_payload_locked(self, now: float) -> Dict[str, Any]:
        downloaded = sum(self._bar_bytes.values()) + self._legacy_downloaded
        dynamic_total = sum(self._bar_totals.values()) + self._legacy_total
        if self._expected_total > 0:
            total = self._expected_total
            if downloaded > total:
                downloaded = total
        else:
            total = dynamic_total
            if total < downloaded:
                total = downloaded
        dt = now - self._last_speed_time
        if dt > 0.05:
            speed = max(0.0, (downloaded - self._last_downloaded) / dt)
        else:
            elapsed = max(0.001, now - self._start_time)
            speed = max(0.0, downloaded / elapsed)
        self._last_emit = now
        self._last_downloaded = downloaded
        self._last_speed_time = now
        return {
            "event": "progress",
            "downloaded": downloaded,
            "total": total,
            "speed": round(speed, 1),
        }


def make_tqdm_class(reporter: ProgressReporter):
    """构造兼容 huggingface_hub 的最小 tqdm 实现，仅对字节进度条按文件去重上报。"""

    class ProgressTqdm:
        def __init__(self, iterable=None, *args, **kwargs) -> None:
            self._iterable = iterable
            self.total = kwargs.get("total")
            self.initial = int(kwargs.get("initial") or 0)
            self.n = self.initial
            self.unit = str(kwargs.get("unit") or "")
            self.desc = str(kwargs.get("desc") or "")
            self.disable = bool(kwargs.get("disable", False))
            self._is_byte_bar = self.unit.upper() in ("B", "BYTES")
            clean_desc = self.desc.strip()
            self._bar_key = clean_desc if clean_desc else reporter.next_anon_key()
            if self._is_byte_bar:
                bar_total = int(self.total) if self.total else None
                reporter.update_bar(self._bar_key, self.initial, bar_total)

        def __iter__(self):
            if self._iterable is None:
                return
            for item in self._iterable:
                yield item
                self.update(1)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.close()
            return False

        def update(self, n=1):
            if n is None:
                n = 1
            self.n += n
            if self._is_byte_bar and n > 0:
                bar_total = int(self.total) if self.total else None
                reporter.update_bar(self._bar_key, int(self.n), bar_total)
            return True

        def reset(self, total=None):
            self.n = 0
            if total is not None:
                self.total = total
                if self._is_byte_bar:
                    reporter.update_bar(self._bar_key, 0, int(total))

        def set_description(self, desc=None, refresh=True):
            if desc is not None:
                self.desc = str(desc)
                clean_desc = self.desc.strip()
                if self._is_byte_bar and clean_desc and clean_desc != self._bar_key:
                    reporter.rename_bar(self._bar_key, clean_desc)
                    self._bar_key = clean_desc

        def set_description_str(self, desc=None, refresh=True):
            self.set_description(desc, refresh=refresh)

        def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
            return None

        def set_postfix_str(self, s="", refresh=True):
            return None

        def refresh(self, nolock=False, lock_args=None):
            return None

        def clear(self, nolock=False):
            return None

        def close(self):
            return None

        @classmethod
        def get_lock(cls):
            return _TQDM_LOCK

        @classmethod
        def set_lock(cls, lock):
            global _TQDM_LOCK
            _TQDM_LOCK = lock

        @classmethod
        def write(cls, s, file=None, end="\n", nolock=False):
            target = file or sys.stderr
            target.write(f"{s}{end}")
            target.flush()

        @classmethod
        def external_write_mode(cls, file=None, nolock=False):
            class _NoopCtx:
                def __enter__(self):
                    return None

                def __exit__(self, exc_type, exc, tb):
                    return False

            return _NoopCtx()

    return ProgressTqdm


def _is_auth_or_gated_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "gated" in name or "gated" in msg:
        return True
    if "401" in msg or "403" in msg or "unauthorized" in msg or "forbidden" in msg:
        return True
    return False


_RE_QUANT_BITS = re.compile(r"(?:^|[-_./\s])([234568])\s*-?\s*bit(?:$|[-_./\s])", re.I)
_RE_PARAMS_TOKEN = re.compile(r"(?:^|[-_./\s])(\d+(?:\.\d+)?)\s*([bBmM])(?:$|[-_./\s])")
_RE_UNSUPPORTED_FORMAT = re.compile(r"(?:^|[-_./])(gguf|onnx|tflite|coreml|openvino|tensorrt)(?:$|[-_./])", re.I)
_UNSUPPORTED_FORMAT_TAGS = {"gguf", "onnx", "tflite", "coreml", "openvino", "tensorrt"}
_RE_QWEN3_ASR = re.compile(r"qwen3[-_]?asr", re.I)
_RE_QWEN3_TTS = re.compile(r"qwen3[-_]?tts", re.I)


def is_hf_model_usable(repo_id: str, pipeline_tag: str, tags: List[str], backend: str = "mlx") -> bool:
    """判断 Hugging Face 模型是否可在当前 TuneDesk 后端直接扫描入库并运行。"""
    repo = (repo_id or "").strip().lower()
    ptag = (pipeline_tag or "").strip().lower()
    tag_set = {str(t).strip().lower() for t in (tags or []) if t}
    is_torch = (backend or "").strip().lower() == "torch"

    if _RE_UNSUPPORTED_FORMAT.search(repo):
        return False
    if (tag_set & _UNSUPPORTED_FORMAT_TAGS) and "safetensors" not in tag_set:
        return False
    if is_torch and (repo.startswith("mlx-community/") or ("mlx" in tag_set and "transformers" not in tag_set)):
        return False

    if ptag in ("text-generation", "image-text-to-text"):
        return True
    if ptag == "automatic-speech-recognition":
        return bool(_RE_QWEN3_ASR.search(repo) or any(_RE_QWEN3_ASR.search(t) for t in tag_set))
    if ptag == "text-to-speech":
        return bool(_RE_QWEN3_TTS.search(repo) or any(_RE_QWEN3_TTS.search(t) for t in tag_set))
    return False


def _detect_quant_bits(repo_id: str, tags: List[str]) -> int:
    lower_tags = [str(t).lower() for t in tags]
    for tag in lower_tags:
        if tag in ("2-bit", "2bit"):
            return 2
        if tag in ("3-bit", "3bit"):
            return 3
        if tag in ("4-bit", "4bit", "mxfp4", "nf4", "fp4"):
            return 4
        if tag in ("5-bit", "5bit"):
            return 5
        if tag in ("6-bit", "6bit"):
            return 6
        if tag in ("8-bit", "8bit", "int8", "fp8"):
            return 8
    m = _RE_QUANT_BITS.search(repo_id or "")
    if m:
        return int(m.group(1))
    if "mxfp4" in (repo_id or "").lower() or "int4" in (repo_id or "").lower():
        return 4
    if "int8" in (repo_id or "").lower() or "fp8" in (repo_id or "").lower():
        return 8
    return 0


def _bits_per_quant_param(quant_bits: int) -> float:
    return {
        2: 2.5,
        3: 3.5,
        4: 4.56,
        5: 5.5,
        6: 6.5,
        8: 8.5,
    }.get(quant_bits, 4.56)


def _estimate_model_size(repo_id: str, tags: List[str], st_info: Any) -> tuple[int, int, int]:
    """根据 safetensors 参数分布与量化标识估算 (params_total, quant_bits, est_size_bytes)。"""
    quant_bits = _detect_quant_bits(repo_id, tags)
    params_total = 0
    est_bytes = 0.0

    if st_info is not None:
        raw_total = getattr(st_info, "total", None)
        if raw_total is None and isinstance(st_info, dict):
            raw_total = st_info.get("total")
        if raw_total:
            try:
                params_total = int(raw_total)
            except (TypeError, ValueError):
                params_total = 0

        raw_params = getattr(st_info, "parameters", None)
        if raw_params is None and isinstance(st_info, dict):
            raw_params = st_info.get("parameters")
        if isinstance(raw_params, dict) and raw_params:
            dtype_sum = 0
            for dtype_name, cnt_raw in raw_params.items():
                try:
                    cnt = int(cnt_raw or 0)
                except (TypeError, ValueError):
                    continue
                if cnt <= 0:
                    continue
                dtype_sum += cnt
                dt = str(dtype_name).upper()
                if dt in ("BF16", "F16", "FP16"):
                    est_bytes += cnt * 2.0
                elif dt in ("F32", "FP32", "I32"):
                    est_bytes += cnt * 4.0
                elif dt in ("F64", "I64"):
                    est_bytes += cnt * 8.0
                elif dt in ("F8_E4M3", "F8_E5M2", "F8_E8M0", "I8", "U8", "BOOL"):
                    est_bytes += cnt * 1.0
                elif dt == "U32":
                    bpp = _bits_per_quant_param(quant_bits) / 8.0 if (quant_bits > 0 or "mlx" in (repo_id or "").lower() or "mlx" in [str(t).lower() for t in tags]) else 4.0
                    est_bytes += cnt * bpp
                elif dt == "I16" or dt == "U16":
                    est_bytes += cnt * 2.0
                else:
                    est_bytes += cnt * 2.0
            if params_total <= 0:
                params_total = dtype_sum

    if est_bytes <= 0 and params_total <= 0:
        # safetensors 元信息缺失时，回退解析仓库名中的参数量标记（如 3B / 0.5B / 7B / 500M）
        for m in _RE_PARAMS_TOKEN.finditer(repo_id or ""):
            val = float(m.group(1))
            unit = m.group(2).lower()
            cand = int(val * (1e9 if unit == "b" else 1e6))
            if cand >= 50_000_000:
                params_total = cand
                break

    if est_bytes <= 0 and params_total > 0:
        bpp = (_bits_per_quant_param(quant_bits) / 8.0) if quant_bits > 0 else 2.0
        est_bytes = params_total * bpp

    return int(params_total), int(quant_bits), int(round(est_bytes))


def _configure_hf_http_timeout(connect_timeout: float = 6.0, read_timeout: float = 12.0) -> None:
    """为元信息与搜索请求设置 HTTP 超时，避免镜像站不可达时无限挂起。"""
    try:
        from huggingface_hub.utils import _http as hf_http  # type: ignore

        base_factory = getattr(hf_http, "default_client_factory", None)
        set_factory = getattr(hf_http, "set_client_factory", None)
        httpx_mod = getattr(hf_http, "httpx2", None)
        if base_factory is None or set_factory is None or httpx_mod is None:
            return
        timeout = httpx_mod.Timeout(read_timeout, connect=connect_timeout)

        def _timeout_factory():
            client = base_factory()
            client.timeout = timeout
            return client

        set_factory(_timeout_factory)
    except Exception:
        # 兼容较旧版本 huggingface_hub；外层 Go searchTimeout 仍提供硬超时兜底。
        return


def _resolve_usable_query(query: Optional[str], filters: List[str], only_usable: bool) -> Optional[str]:
    """启用可用模型筛选且未填关键词时，为 ASR/TTS 默认补充 Qwen3 搜索词以快速命中可用模型。"""
    q = (query or "").strip() or None
    if q is not None or not only_usable or len(filters) != 1:
        return q
    only_filter = filters[0].strip().lower()
    if only_filter == "automatic-speech-recognition":
        return "Qwen3-ASR"
    if only_filter == "text-to-speech":
        return "Qwen3-TTS"
    return q


def _compute_fetch_cap(
    offset: int,
    limit: int,
    has_size_filter: bool,
    only_usable: bool,
    has_filters: bool,
) -> int:
    """计算 list_models 候选扫描上限，避免默认可用筛选一次性请求 500 条扩展元信息。"""
    target_count = offset + limit + 1
    if has_size_filter:
        return min(max(500, target_count), 1000)
    if only_usable:
        multiplier = 3 if has_filters else 4
        floor = 60 if has_filters else 80
        cap = 200 if has_filters else 240
        return min(max(target_count * multiplier, floor), cap)
    return min(target_count, 520)


def cmd_search(args: argparse.Namespace) -> None:
    HfApi, _ = import_hf_hub()
    _configure_hf_http_timeout()
    endpoint, token = read_hf_config()
    api = HfApi(endpoint=endpoint, token=token)
    author = (getattr(args, "author", "") or "").strip() or None
    filters = [f.strip() for f in (getattr(args, "filter", None) or []) if f and f.strip()]
    offset = max(0, int(getattr(args, "offset", 0) or 0))
    limit = max(1, min(int(args.limit or 20), 100))
    min_params = max(0, int(getattr(args, "min_params", 0) or 0))
    max_params = max(0, int(getattr(args, "max_params", 0) or 0))
    min_bytes = max(0, int(getattr(args, "min_bytes", 0) or 0))
    max_bytes = max(0, int(getattr(args, "max_bytes", 0) or 0))
    only_usable = bool(getattr(args, "only_usable", False))
    backend = (getattr(args, "backend", "mlx") or "mlx").strip().lower()
    query = _resolve_usable_query(args.query, filters, only_usable)
    has_size_filter = min_params > 0 or max_params > 0 or min_bytes > 0 or max_bytes > 0
    fetch_cap = _compute_fetch_cap(offset, limit, has_size_filter, only_usable, bool(filters))

    list_kwargs: Dict[str, Any] = {
        "search": query,
        "limit": fetch_cap,
        "sort": "downloads",
    }
    if author:
        list_kwargs["author"] = author
    if filters:
        list_kwargs["filter"] = filters if len(filters) > 1 else filters[0]

    expand_fields = [
        "author",
        "downloads",
        "likes",
        "pipeline_tag",
        "tags",
        "safetensors",
        "gated",
        "private",
    ]
    try:
        models_iter = api.list_models(**list_kwargs, expand=expand_fields)
    except TypeError:
        # 兼容较旧版本 huggingface_hub 不支持 expand 参数
        models_iter = api.list_models(**list_kwargs)

    target_count = offset + limit + 1
    matched_items = []
    for m in models_iter:
        repo_id = getattr(m, "id", "") or ""
        tags = list(getattr(m, "tags", None) or [])
        pipeline_tag = getattr(m, "pipeline_tag", None) or ""
        if only_usable and not is_hf_model_usable(repo_id, pipeline_tag, tags, backend):
            continue
        params_total, quant_bits, est_size_bytes = _estimate_model_size(
            repo_id, tags, getattr(m, "safetensors", None)
        )
        if has_size_filter:
            if (min_params > 0 or max_params > 0) and params_total <= 0:
                continue
            if min_params > 0 and params_total < min_params:
                continue
            if max_params > 0 and params_total > max_params:
                continue
            if (min_bytes > 0 or max_bytes > 0) and est_size_bytes <= 0:
                continue
            if min_bytes > 0 and est_size_bytes < min_bytes:
                continue
            if max_bytes > 0 and est_size_bytes > max_bytes:
                continue
        m_author = getattr(m, "author", None) or (
            repo_id.split("/", 1)[0] if "/" in repo_id else ""
        )
        last_mod = getattr(m, "last_modified", None)
        if hasattr(last_mod, "isoformat"):
            last_mod_str = last_mod.isoformat()
        elif last_mod is not None:
            last_mod_str = str(last_mod)
        else:
            last_mod_str = ""
        matched_items.append(
            {
                "repo_id": repo_id,
                "author": m_author,
                "downloads": int(getattr(m, "downloads", 0) or 0),
                "likes": int(getattr(m, "likes", 0) or 0),
                "pipeline_tag": pipeline_tag,
                "tags": tags,
                "last_modified": last_mod_str,
                "gated": bool(getattr(m, "gated", False)),
                "private": bool(getattr(m, "private", False)),
                "params_total": params_total,
                "quant_bits": quant_bits,
                "est_size_bytes": est_size_bytes,
            }
        )
        if len(matched_items) >= target_count:
            break

    has_more = len(matched_items) > offset + limit and (offset + limit) < 500
    items = matched_items[offset : offset + limit]
    emit({"event": "done", "items": items, "has_more": has_more})


def cmd_info(args: argparse.Namespace) -> None:
    HfApi, _ = import_hf_hub()
    _configure_hf_http_timeout()
    endpoint, token = read_hf_config()
    api = HfApi(endpoint=endpoint, token=token)
    info = api.model_info(repo_id=args.repo_id, files_metadata=True)
    siblings = getattr(info, "siblings", None) or []
    total_bytes = sum(int(getattr(s, "size", 0) or 0) for s in siblings)
    emit(
        {
            "event": "done",
            "repo_id": args.repo_id,
            "total_bytes": total_bytes,
            "gated": bool(getattr(info, "gated", False)),
            "private": bool(getattr(info, "private", False)),
            "siblings_count": len(siblings),
            "library_name": getattr(info, "library_name", None) or "",
            "pipeline_tag": getattr(info, "pipeline_tag", None) or "",
        }
    )


def cmd_download(args: argparse.Namespace) -> None:
    HfApi, snapshot_download = import_hf_hub()
    endpoint, token = read_hf_config()
    repo_id = args.repo_id.strip()
    cache_dir = os.path.abspath(os.path.expanduser(args.cache_dir))
    os.makedirs(cache_dir, exist_ok=True)

    expected_total = 0
    try:
        api = HfApi(endpoint=endpoint, token=token)
        info = api.model_info(repo_id=repo_id, files_metadata=True)
        siblings = getattr(info, "siblings", None) or []
        expected_total = sum(int(getattr(s, "size", 0) or 0) for s in siblings)
    except Exception as exc:
        if _is_auth_or_gated_error(exc):
            raise
        sys.stderr.write(f"[hf_helper] 预查模型元信息失败，继续尝试下载: {type(exc).__name__}: {exc}\n")

    reporter = ProgressReporter(expected_total=expected_total, interval=0.3)
    progress_cls = make_tqdm_class(reporter)

    dl_kwargs: Dict[str, Any] = {
        "repo_id": repo_id,
        "cache_dir": cache_dir,
        "token": token,
        "tqdm_class": progress_cls,
    }
    if endpoint:
        dl_kwargs["endpoint"] = endpoint
    try:
        local_path = snapshot_download(**dl_kwargs)
    except TypeError:
        dl_kwargs.pop("endpoint", None)
        local_path = snapshot_download(**dl_kwargs)
    reporter.flush()
    emit({"event": "done", "path": local_path})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hugging Face Hub 辅助脚本")
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="搜索模型")
    p_search.add_argument("--query", default="", help="搜索关键词")
    p_search.add_argument("--author", default="", help="按作者/组织过滤（可选）")
    p_search.add_argument("--filter", action="append", default=[], help="按标签或任务过滤（可重复）")
    p_search.add_argument("--offset", type=int, default=0, help="分页偏移量")
    p_search.add_argument("--limit", type=int, default=20, help="返回条数上限")
    p_search.add_argument("--min-params", type=int, default=0, help="最小参数量（0 表示不限）")
    p_search.add_argument("--max-params", type=int, default=0, help="最大参数量（0 表示不限）")
    p_search.add_argument("--min-bytes", type=int, default=0, help="最小估算下载字节数（0 表示不限）")
    p_search.add_argument("--max-bytes", type=int, default=0, help="最大估算下载字节数（0 表示不限）")
    p_search.add_argument("--only-usable", action="store_true", help="仅返回 TuneDesk 当前后端可直用模型")
    p_search.add_argument("--backend", default="mlx", help="当前运行后端（mlx / torch）")
    p_search.set_defaults(func=cmd_search)

    p_info = sub.add_parser("info", help="查询模型元信息与大小")
    p_info.add_argument("--repo-id", required=True, help="模型仓库 ID")
    p_info.set_defaults(func=cmd_info)

    p_dl = sub.add_parser("download", help="下载模型到本地 HF 缓存目录")
    p_dl.add_argument("--repo-id", required=True, help="模型仓库 ID")
    p_dl.add_argument("--cache-dir", required=True, help="HF 缓存目录")
    p_dl.set_defaults(func=cmd_download)

    return parser


def main() -> int:
    # 将第三方库 stdout 杂项输出统一导入 stderr，保证 stdout 仅含结构化 JSON 行
    sys.stdout = sys.stderr
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
        return 0
    except KeyboardInterrupt:
        emit({"event": "error", "message": "操作已取消。"})
        return 130
    except SystemExit:
        raise
    except Exception as exc:
        emit({"event": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
