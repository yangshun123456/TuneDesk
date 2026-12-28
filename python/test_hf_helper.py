"""hf_helper.py 可用模型筛选规则的纯标准库单元测试。"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parent


def _load_hf_helper():
    path = PYTHON_DIR / "hf_helper.py"
    spec = importlib.util.spec_from_file_location("hf_helper_test_mod", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hf_helper_test_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestHFHelperUsability(unittest.TestCase):
    def setUp(self) -> None:
        self.hf = _load_hf_helper()

    def test_asr_and_tts_filtering(self) -> None:
        cases = [
            # (repo_id, pipeline_tag, tags, backend, want)
            ("openai/whisper-small", "automatic-speech-recognition", ["transformers", "safetensors"], "mlx", False),
            ("openai/whisper-large-v3-turbo", "automatic-speech-recognition", ["safetensors"], "torch", False),
            ("handy-computer/Qwen3-ASR-0.6B-gguf", "automatic-speech-recognition", ["gguf"], "mlx", False),
            ("Qwen/Qwen3-ASR-0.6B", "automatic-speech-recognition", ["safetensors", "qwen3_asr"], "mlx", True),
            ("Qwen/Qwen3-ASR-0.6B", "automatic-speech-recognition", ["safetensors", "qwen3_asr"], "torch", True),
            ("mlx-community/Qwen3-ASR-0.6B-8bit", "automatic-speech-recognition", ["mlx", "safetensors"], "mlx", True),
            ("mlx-community/Qwen3-ASR-0.6B-8bit", "automatic-speech-recognition", ["mlx", "safetensors"], "torch", False),
            ("hexgrad/Kokoro-82M", "text-to-speech", ["safetensors"], "mlx", False),
            ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "text-to-speech", ["safetensors"], "torch", True),
            ("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit", "text-to-speech", ["mlx", "safetensors"], "mlx", True),
            ("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit", "text-to-speech", ["mlx", "safetensors"], "torch", False),
            ("demo/Qwen3-TTS-onnx", "text-to-speech", ["onnx"], "torch", False),
        ]
        for repo_id, ptag, tags, backend, want in cases:
            with self.subTest(repo_id=repo_id, backend=backend):
                self.assertEqual(self.hf.is_hf_model_usable(repo_id, ptag, tags, backend), want)

    def test_llm_vlm_and_unsupported_categories(self) -> None:
        cases = [
            ("mlx-community/Qwen2.5-3B-Instruct-4bit", "text-generation", ["mlx", "safetensors"], "mlx", True),
            ("mlx-community/Qwen2.5-3B-Instruct-4bit", "text-generation", ["mlx", "safetensors"], "torch", False),
            ("Qwen/Qwen2.5-3B-Instruct", "text-generation", ["transformers", "safetensors"], "torch", True),
            ("bartowski/Qwen2.5-7B-Instruct-GGUF", "text-generation", ["gguf"], "mlx", False),
            ("Qwen/Qwen2.5-VL-7B-Instruct", "image-text-to-text", ["transformers", "safetensors"], "torch", True),
            ("mlx-community/Qwen2.5-VL-3B-Instruct-4bit", "image-text-to-text", ["mlx", "safetensors"], "mlx", True),
            ("stabilityai/stable-diffusion-xl-base-1.0", "text-to-image", ["diffusers"], "mlx", False),
            ("facebook/wav2vec2-base", "audio-classification", ["safetensors"], "torch", False),
            ("some/unknown-repo", "", ["safetensors"], "mlx", False),
        ]
        for repo_id, ptag, tags, backend, want in cases:
            with self.subTest(repo_id=repo_id, backend=backend):
                self.assertEqual(self.hf.is_hf_model_usable(repo_id, ptag, tags, backend), want)

    def test_fetch_cap_and_usable_query_plan(self) -> None:
        # 默认可用筛选不应再一次性向镜像请求 500 条扩展元信息
        self.assertEqual(self.hf._compute_fetch_cap(0, 20, False, True, True), 63)
        self.assertEqual(self.hf._compute_fetch_cap(0, 20, False, True, False), 84)
        # 参数量/体积筛选仍保留大窗口扫描
        self.assertEqual(self.hf._compute_fetch_cap(0, 20, True, True, True), 500)
        # 关闭可用筛选维持轻量拉取
        self.assertEqual(self.hf._compute_fetch_cap(0, 20, False, False, True), 21)

        # ASR/TTS 且关键词为空时默认补全 Qwen3 搜索词以快速命中
        self.assertEqual(self.hf._resolve_usable_query("", ["automatic-speech-recognition"], True), "Qwen3-ASR")
        self.assertEqual(self.hf._resolve_usable_query("", ["text-to-speech"], True), "Qwen3-TTS")
        self.assertIsNone(self.hf._resolve_usable_query("", ["text-generation"], True))
        self.assertEqual(self.hf._resolve_usable_query("custom", ["text-to-speech"], True), "custom")
        self.assertIsNone(self.hf._resolve_usable_query("", ["text-to-speech"], False))


if __name__ == "__main__":
    unittest.main()
