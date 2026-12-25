"""asr_helper.py 与 tts_helper.py 的纯标准库单元测试（使用 stub 隔离第三方依赖）。"""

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


class TestTTSHelper(unittest.TestCase):
    def setUp(self) -> None:
        self.tts = _load_module("tts_helper_test_mod", "tts_helper.py")

    def test_validate_tts_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "不能为空"):
            self.tts.validate_tts_args("   ", "zf_xiaobei", "z", 1.0)
        with self.assertRaisesRegex(ValueError, "5000"):
            self.tts.validate_tts_args("a" * 5001, "zf_xiaobei", "z", 1.0)
        with self.assertRaisesRegex(ValueError, "暂不支持"):
            self.tts.validate_tts_args("hello", "jf_alpha", "j", 1.0)
        with self.assertRaisesRegex(ValueError, "0.7"):
            self.tts.validate_tts_args("hello", "af_heart", "a", 0.5)
        with self.assertRaisesRegex(ValueError, "1.5"):
            self.tts.validate_tts_args("hello", "af_heart", "a", 1.8)
        with self.assertRaisesRegex(ValueError, "0.7"):
            self.tts.validate_tts_args("hello", "af_heart", "a", float("nan"))

        self.tts.validate_tts_args("你好", "zf_xiaobei", "z", 1.0)
        self.tts.validate_tts_args("Hello", "af_heart", "a", 0.7)
        self.tts.validate_tts_args("Cheerio", "bf_emma", "b", 1.5)

    def test_missing_espeak_returns_actionable_cn_error(self) -> None:
        with mock.patch.object(self.tts, "find_espeak_ng", return_value=""):
            with self.assertRaises(RuntimeError) as ctx_darwin:
                with mock.patch.object(self.tts.sys, "platform", "darwin"):
                    self.tts.ensure_espeak_ng()
            self.assertIn("brew install espeak-ng", str(ctx_darwin.exception))

            with self.assertRaises(RuntimeError) as ctx_win:
                with mock.patch.object(self.tts.sys, "platform", "win32"):
                    self.tts.ensure_espeak_ng()
            self.assertIn("msi", str(ctx_win.exception).lower())

    def test_synthesize_writes_wav_with_stub_pipeline(self) -> None:
        events: list[dict] = []
        written: dict = {}

        class FakeArray:
            def __init__(self, data):
                self._data = list(data)

            def __len__(self):
                return len(self._data)

            def tolist(self):
                return list(self._data)

        class FakePipeline:
            def __init__(self, lang_code):
                self.lang_code = lang_code

            def __call__(self, text, voice=None, speed=1.0):
                yield ("g", "p", FakeArray([0.0, 0.1, -0.1, 0.0]))
                yield ("g2", "p2", FakeArray([0.2, -0.2]))

        class FakeSoundfile:
            @staticmethod
            def write(path, data, samplerate):
                written["path"] = path
                written["len"] = len(data)
                written["samplerate"] = samplerate
                Path(path).write_bytes(b"RIFFWAVE")

        with tempfile.TemporaryDirectory() as tmp:
            out_wav = str(Path(tmp) / "out.wav")
            custom_espeak = str(Path(tmp) / "bin" / "espeak-ng")
            cache_dir = str(Path(tmp) / "tts-cache")
            with mock.patch.dict(os.environ, {"HF_HOME": "/should/be/overridden", "PATH": "/usr/bin"}, clear=False):
                with mock.patch.object(self.tts, "find_espeak_ng", return_value=custom_espeak):
                    result = self.tts.run_synthesize(
                        text="你好世界",
                        voice="zf_xiaobei",
                        lang="z",
                        speed=1.1,
                        output_path=out_wav,
                        cache_dir=cache_dir,
                        pipeline_cls=FakePipeline,
                        soundfile_mod=FakeSoundfile,
                        emit_fn=events.append,
                    )
                self.assertEqual(os.environ["HF_HOME"], cache_dir)
                self.assertIn(os.path.dirname(custom_espeak), os.environ["PATH"])
                self.assertEqual(os.environ["PHONEMIZER_ESPEAK_PATH"], custom_espeak)

        self.assertEqual(written["samplerate"], 24000)
        self.assertEqual(written["len"], 6)
        self.assertEqual(result["sample_rate"], 24000)
        self.assertAlmostEqual(result["duration_sec"], 6 / 24000.0, places=5)
        self.assertEqual([e["event"] for e in events][-1], "done")


if __name__ == "__main__":
    unittest.main()
