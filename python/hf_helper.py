#!/usr/bin/env python3
"""Hugging Face Hub 辅助脚本：搜索、元信息查询与带节流进度的模型下载。

所有输出以单行 JSON 写入 stdout（event: progress | done | error），
第三方库产生的杂项打印统一重定向到 stderr。
"""

import argparse
import json
import os
import sys
import threading
import time
from typing import Any, Dict, Optional

# 必须在导入 huggingface_hub 之前关闭遥测
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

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
    """线程安全的字节进度节流器（默认每 ~300ms 输出一次）。"""

    def __init__(self, expected_total: int = 0, interval: float = 0.3) -> None:
        self._lock = threading.Lock()
        self._interval = interval
        self._expected_total = max(0, int(expected_total or 0))
        self._dynamic_total = 0
        self._downloaded = 0
        self._start_time = time.monotonic()
        self._last_emit = 0.0
        self._last_downloaded = 0
        self._last_speed_time = self._start_time

    def add_total(self, total: int) -> None:
        if total and total > 0:
            with self._lock:
                self._dynamic_total += int(total)

    def add_bytes(self, delta: int) -> None:
        if not delta:
            return
        payload = None
        now = time.monotonic()
        with self._lock:
            self._downloaded = max(0, self._downloaded + int(delta))
            if self._last_emit == 0.0 or (now - self._last_emit) >= self._interval:
                payload = self._build_payload_locked(now)
        if payload is not None:
            emit(payload)

    def flush(self) -> None:
        now = time.monotonic()
        with self._lock:
            payload = self._build_payload_locked(now)
        emit(payload)

    def _build_payload_locked(self, now: float) -> Dict[str, Any]:
        total = self._expected_total if self._expected_total > 0 else self._dynamic_total
        if total < self._downloaded:
            total = self._downloaded
        dt = now - self._last_speed_time
        if dt > 0.05:
            speed = max(0.0, (self._downloaded - self._last_downloaded) / dt)
        else:
            elapsed = max(0.001, now - self._start_time)
            speed = max(0.0, self._downloaded / elapsed)
        self._last_emit = now
        self._last_downloaded = self._downloaded
        self._last_speed_time = now
        return {
            "event": "progress",
            "downloaded": self._downloaded,
            "total": total,
            "speed": round(speed, 1),
        }


def make_tqdm_class(reporter: ProgressReporter):
    """构造兼容 huggingface_hub 的最小 tqdm 实现，仅对字节进度条累加下载量。"""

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
            if self._is_byte_bar:
                if self.total:
                    reporter.add_total(int(self.total))
                if self.initial > 0:
                    reporter.add_bytes(self.initial)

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
                reporter.add_bytes(int(n))
            return True

        def reset(self, total=None):
            if self._is_byte_bar and self.n > 0:
                reporter.add_bytes(-int(self.n))
            self.n = 0
            if total is not None:
                old_total = int(self.total or 0)
                self.total = total
                if self._is_byte_bar and int(total) > old_total:
                    reporter.add_total(int(total) - old_total)

        def set_description(self, desc=None, refresh=True):
            if desc is not None:
                self.desc = str(desc)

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


def cmd_search(args: argparse.Namespace) -> None:
    HfApi, _ = import_hf_hub()
    endpoint, token = read_hf_config()
    api = HfApi(endpoint=endpoint, token=token)
    query = (args.query or "").strip() or None
    limit = max(1, min(int(args.limit or 20), 100))

    models = api.list_models(search=query, limit=limit, sort="downloads")
    items = []
    for m in models:
        repo_id = getattr(m, "id", "") or ""
        author = getattr(m, "author", None) or (
            repo_id.split("/", 1)[0] if "/" in repo_id else ""
        )
        last_mod = getattr(m, "last_modified", None)
        if hasattr(last_mod, "isoformat"):
            last_mod_str = last_mod.isoformat()
        elif last_mod is not None:
            last_mod_str = str(last_mod)
        else:
            last_mod_str = ""
        tags = list(getattr(m, "tags", None) or [])
        items.append(
            {
                "repo_id": repo_id,
                "author": author,
                "downloads": int(getattr(m, "downloads", 0) or 0),
                "likes": int(getattr(m, "likes", 0) or 0),
                "pipeline_tag": getattr(m, "pipeline_tag", None) or "",
                "tags": tags,
                "last_modified": last_mod_str,
                "gated": bool(getattr(m, "gated", False)),
                "private": bool(getattr(m, "private", False)),
            }
        )
    emit({"event": "done", "items": items})


def cmd_info(args: argparse.Namespace) -> None:
    HfApi, _ = import_hf_hub()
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

    local_path = snapshot_download(
        repo_id=repo_id,
        cache_dir=cache_dir,
        token=token,
        tqdm_class=progress_cls,
    )
    reporter.flush()
    emit({"event": "done", "path": local_path})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hugging Face Hub 辅助脚本")
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="搜索模型")
    p_search.add_argument("--query", default="", help="搜索关键词")
    p_search.add_argument("--limit", type=int, default=20, help="返回条数上限")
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
