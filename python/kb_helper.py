#!/usr/bin/env python3
"""知识库辅助脚本：PDF/DOCX 文本提取、fastembed 模型下载、本地 CPU 向量推理与环境探测。

所有结构化结果以单行 JSON 写入原始 stdout，第三方库输出统一重定向到 stderr。
"""

import argparse
import importlib.util
import json
import math
import os
import sys
from typing import Any, Dict, List

# 必须在导入任何第三方库前设置环境变量并隔离 stdout
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["NO_COLOR"] = "1"

_REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

DEFAULT_EMBED_MODEL = "BAAI/bge-small-zh-v1.5"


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


def _l2_normalize(vec: Any) -> List[float]:
    vals = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in vals))
    if norm > 0.0:
        return [x / norm for x in vals]
    return vals


def _extract_pdf(file_path: str) -> None:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        fail("未安装 pypdf：请先在「知识库」或「环境设置」中安装知识库组件。")

    try:
        reader = PdfReader(file_path)
    except Exception as exc:
        fail(f"读取 PDF 文件失败：{exc}")

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception:
            decrypted = 0
        if not decrypted:
            fail("PDF 文件已加密，无法直接提取文本，请先解除密码保护后重试。")

    try:
        pages = len(reader.pages)
        parts: List[str] = []
        for page in reader.pages:
            raw_text = (page.extract_text() or "").strip()
            if raw_text:
                parts.append(raw_text)
    except Exception as exc:
        fail(f"解析 PDF 页面文本失败：{exc}")

    text = "\n\n".join(parts).strip()
    if not text:
        fail("PDF 未提取到可用文本（可能是扫描件或纯图片 PDF），当前暂不支持 OCR。")

    emit({"event": "result", "text": text, "pages": pages})


def _extract_docx(file_path: str) -> None:
    try:
        from docx import Document  # type: ignore
    except ImportError:
        fail("未安装 python-docx：请先在「知识库」或「环境设置」中安装知识库组件。")

    try:
        doc = Document(file_path)
    except Exception as exc:
        fail(f"读取 DOCX 文档失败：{exc}")

    blocks: List[str] = []
    for para in doc.paragraphs:
        line = (para.text or "").strip()
        if line:
            blocks.append(line)

    for table in doc.tables:
        for row in table.rows:
            seen_tcs = set()
            cells: List[str] = []
            for cell in row.cells:
                tc_id = id(cell._tc)
                if tc_id in seen_tcs:
                    continue
                seen_tcs.add(tc_id)
                cell_text = " ".join(
                    part.strip() for part in (cell.text or "").splitlines() if part.strip()
                )
                if cell_text:
                    cells.append(cell_text)
            if cells:
                blocks.append(" | ".join(cells))

    text = "\n".join(blocks).strip()
    if not text:
        fail("DOCX 文档未提取到可用文本内容。")

    emit({"event": "result", "text": text, "pages": 1})


def cmd_extract(args: argparse.Namespace) -> None:
    file_path = args.file
    if not file_path or not os.path.isfile(file_path):
        fail(f"找不到要解析的文件：{file_path}")

    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    if ext == ".pdf":
        _extract_pdf(file_path)
    elif ext == ".docx":
        _extract_docx(file_path)
    else:
        fail(f"不支持的文档格式：{ext or '(无扩展名)'}，仅支持 .pdf 与 .docx。")


def cmd_download_model(args: argparse.Namespace) -> None:
    cache_dir = (args.cache_dir or "").strip()
    if not cache_dir:
        fail("必须通过 --cache-dir 指定模型缓存目录。")
    model_name = (args.model or DEFAULT_EMBED_MODEL).strip()

    try:
        from fastembed import TextEmbedding  # type: ignore
    except ImportError:
        fail("未安装 fastembed：请先在「知识库」或「环境设置」中安装知识库组件。")

    try:
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["FASTEMBED_CACHE_PATH"] = cache_dir
        model = TextEmbedding(
            model_name=model_name,
            cache_dir=cache_dir,
            providers=["CPUExecutionProvider"],
        )
        probe_vec = next(iter(model.embed(["probe"])))
        dim = int(len(probe_vec))
    except Exception as exc:
        fail(str(exc))

    emit({"event": "done", "model": model_name, "dim": dim, "cache_dir": cache_dir})


def cmd_embed(args: argparse.Namespace) -> None:
    cache_dir = (args.cache_dir or "").strip()
    if not cache_dir:
        fail("必须通过 --cache-dir 指定模型缓存目录。")
    model_name = (args.model or DEFAULT_EMBED_MODEL).strip()

    raw_input = sys.stdin.read()
    try:
        texts = json.loads(raw_input)
    except Exception as exc:
        fail(f"输入 JSON 解析失败：{exc}")

    if not isinstance(texts, list) or not all(isinstance(item, str) for item in texts):
        fail("标准输入必须是字符串 JSON 数组。")

    if not texts:
        emit({"event": "result", "dim": 0, "vectors": []})
        return

    # 必须在导入 fastembed 前强制离线，避免导入阶段触发联网检查
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["FASTEMBED_CACHE_PATH"] = cache_dir

    try:
        from fastembed import TextEmbedding  # type: ignore
    except ImportError:
        fail("未安装 fastembed：请先在「知识库」或「环境设置」中安装知识库组件。")

    try:
        # 强制离线与 CPU 推理，避免查询/导入阶段联网卡顿或抢占 GPU
        model = TextEmbedding(
            model_name=model_name,
            cache_dir=cache_dir,
            providers=["CPUExecutionProvider"],
            local_files_only=True,
        )
        vectors = [_l2_normalize(vec) for vec in model.embed(texts)]
        dim = len(vectors[0]) if vectors else 0
    except Exception as exc:
        fail(f"本地向量推理失败：{exc}")

    emit({"event": "result", "dim": dim, "vectors": vectors})


def _is_model_cached(model_name: str, cache_dir: str) -> bool:
    if not cache_dir or not os.path.isdir(cache_dir):
        return False
    slug = model_name.rsplit("/", 1)[-1].lower().strip()
    if not slug:
        return False

    try:
        entries = os.listdir(cache_dir)
    except OSError:
        return False

    for entry in entries:
        if slug not in entry.lower():
            continue
        candidate_dir = os.path.join(cache_dir, entry)
        if not os.path.isdir(candidate_dir):
            continue
        has_onnx = False
        has_tokenizer = False
        for root, _, files in os.walk(candidate_dir, followlinks=True):
            for fname in files:
                fpath = os.path.join(root, fname)
                if not os.path.isfile(fpath):
                    continue
                try:
                    if os.path.getsize(fpath) <= 0:
                        continue
                except OSError:
                    continue
                lower = fname.lower()
                if lower.endswith(".onnx"):
                    has_onnx = True
                elif lower == "tokenizer.json":
                    has_tokenizer = True
            if has_onnx and has_tokenizer:
                return True
    return False


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def cmd_probe(args: argparse.Namespace) -> None:
    model_name = (args.model or DEFAULT_EMBED_MODEL).strip()
    cache_dir = (args.cache_dir or "").strip()
    emit(
        {
            "fastembed": _has_module("fastembed"),
            "pypdf": _has_module("pypdf"),
            "docx": _has_module("docx"),
            "model_ready": _is_model_cached(model_name, cache_dir),
        }
    )


def build_parser() -> _JsonArgumentParser:
    parser = _JsonArgumentParser(prog="kb_helper.py", description="知识库辅助工具")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_extract = subparsers.add_parser("extract", help="提取 PDF 或 DOCX 纯文本")
    p_extract.add_argument("--file", required=True, help="待提取文档路径")
    p_extract.set_defaults(func=cmd_extract)

    p_download = subparsers.add_parser("download-model", help="下载并校验 fastembed 向量模型")
    p_download.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="模型名称")
    p_download.add_argument("--cache-dir", required=True, help="模型缓存目录")
    p_download.set_defaults(func=cmd_download_model)

    p_embed = subparsers.add_parser("embed", help="离线计算文本向量")
    p_embed.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="模型名称")
    p_embed.add_argument("--cache-dir", required=True, help="模型缓存目录")
    p_embed.set_defaults(func=cmd_embed)

    p_probe = subparsers.add_parser("probe", help="快速探测知识库依赖与本地模型缓存")
    p_probe.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="模型名称")
    p_probe.add_argument("--cache-dir", default="", help="模型缓存目录")
    p_probe.set_defaults(func=cmd_probe)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
