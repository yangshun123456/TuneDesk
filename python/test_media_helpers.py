"""asr_helper.py 的纯标准库单元测试（使用 stub 隔离第三方依赖）。"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

PYTHON_DIR = Path(__file__).resolve().parent


def _load_module(name: str, filename: str):
    path = PYTHON_DIR / filename
    if not path.exists():
        raise FileNotFoundError(str(path))
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestASRHelper(unittest.TestCase):
    def setUp(self) -> None:
        self.asr = _load_module("asr_helper_test_mod", "asr_helper.py")

    def test_validate_audio_extension_and_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_ext = Path(tmp) / "note.txt"
            bad_ext.write_text("hi", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "不支持的音频格式"):
                self.asr.validate_audio_file(str(bad_ext))

            ok_wav = Path(tmp) / "ok.wav"
            ok_wav.write_bytes(b"RIFFdemo")
            self.asr.validate_audio_file(str(ok_wav))

            with mock.patch("os.path.getsize", return_value=500 * 1024 * 1024 + 1):
                with self.assertRaisesRegex(ValueError, "500"):
                    self.asr.validate_audio_file(str(ok_wav))

    def test_device_auto_falls_back_to_cpu_on_cuda_dll_error(self) -> None:
        events: list[dict] = []

        class FakeSeg:
            def __init__(self, start: float, end: float, text: str) -> None:
                self.start = start
                self.end = end
                self.text = text

        class FakeInfo:
            language = "zh"
            duration = 2.5

        created: list[tuple[str, str]] = []

        class FakeWhisperModel:
            def __init__(self, model_name, device="cpu", compute_type="int8", download_root=None, **kwargs):
                created.append((device, compute_type))
                if device == "cuda":
                    raise RuntimeError("Could not locate cudnn_ops64_9.dll")

            def transcribe(self, audio_path, language=None, **kwargs):
                return [FakeSeg(0.0, 1.2, "你好"), FakeSeg(1.2, 2.5, "世界")], FakeInfo()

        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "demo.wav"
            audio.write_bytes(b"RIFFdemo")
            result = self.asr.run_transcribe(
                audio_path=str(audio),
                model_name="small",
                language="auto",
                device="auto",
                cache_dir=tmp,
                model_cls=FakeWhisperModel,
                emit_fn=events.append,
            )

        self.assertEqual(created, [("cuda", "float16"), ("cpu", "int8")])
        warnings = [e for e in events if e.get("event") == "warning"]
        self.assertEqual(len(warnings), 1)
        self.assertIn("CPU", warnings[0]["message"])
        segments = [e for e in events if e.get("event") == "segment"]
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0]["text"], "你好")
        done = [e for e in events if e.get("event") == "done"]
        self.assertEqual(len(done), 1)
        self.assertEqual(result["device_used"], "cpu")
        self.assertEqual(result["language"], "zh")
        self.assertEqual(result["text"], "你好 世界")


if __name__ == "__main__":
    unittest.main()
