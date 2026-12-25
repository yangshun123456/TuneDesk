"""qwen_audio_helper.py 的纯标准库单元测试（使用 stub 隔离第三方依赖）。"""

from __future__ import annotations

import importlib.metadata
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


class TestQwenAudioHelper(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_module("qwen_audio_helper_test_mod", "qwen_audio_helper.py")

    def _make_model_dir(self, tmp: str, cfg: dict) -> str:
        model_dir = Path(tmp) / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return str(model_dir)

    def test_probe_mlx_and_torch(self) -> None:
        buf = io.StringIO()
        versions = {
            "mlx-audio": "0.2.5",
            "soundfile": "0.13.1",
            "av": "14.0.0",
            "qwen-asr": "0.0.6",
            "qwen-tts": "0.1.0",
            "transformers": "4.57.6",
        }

        def fake_ver(pkg: str) -> str:
            if pkg in versions:
                return versions[pkg]
            raise importlib.metadata.PackageNotFoundError(pkg)

        with mock.patch("importlib.metadata.version", side_effect=fake_ver), mock.patch.object(
            self.mod, "_REAL_STDOUT", buf
        ):
            self.mod.cmd_probe("mlx")
            self.mod.cmd_probe("torch")

        lines = [json.loads(line) for line in buf.getvalue().strip().splitlines()]
        self.assertEqual(lines[0]["event"], "probe")
        self.assertEqual(lines[0]["backend"], "mlx")
        self.assertTrue(lines[0]["mlx_audio"])
        self.assertEqual(lines[0]["mlx_audio_version"], "0.2.5")
        self.assertTrue(lines[0]["soundfile"])
        self.assertTrue(lines[0]["av"])

        self.assertEqual(lines[1]["event"], "probe")
        self.assertEqual(lines[1]["backend"], "torch")
        self.assertTrue(lines[1]["qwen_asr"])
        self.assertTrue(lines[1]["qwen_tts"])
        self.assertTrue(lines[1]["av"])
        self.assertEqual(lines[1]["transformers_version"], "4.57.6")

    def test_decode_audio_to_temp_wav_cleans_up_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "clip.m4a"
            src.write_bytes(b"fake-m4a")

            class FakeFrame:
                def to_ndarray(self):
                    return [[0, 100, -100, 50]]

            class FakeStream:
                type = "audio"

            class FakeInContainer:
                def __init__(self) -> None:
                    self.streams = types.SimpleNamespace(audio=[FakeStream()])

                def decode(self, audio=0):
                    return [FakeFrame()]

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            class FakeResampler:
                def __init__(self, **kwargs) -> None:
                    pass

                def resample(self, frame):
                    return [frame]

            fake_av = types.SimpleNamespace(
                open=lambda path, mode="r": FakeInContainer(),
                AudioResampler=FakeResampler,
            )

            captured_path = ""
            with mock.patch.dict(sys.modules, {"av": fake_av}):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    with self.mod.prepared_audio_wav(str(src), target_sr=16000) as wav_path:
                        captured_path = wav_path
                        self.assertTrue(wav_path.endswith(".wav"))
                        self.assertTrue(os.path.isfile(wav_path))
                        raise RuntimeError("boom")

            self.assertTrue(captured_path)
            self.assertFalse(os.path.exists(captured_path))

    def test_asr_mlx_with_and_without_segments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = self._make_model_dir(tmp, {"model_type": "qwen3_asr"})
            audio_path = Path(tmp) / "test.wav"
            audio_path.write_bytes(b"RIFFdemo")

            events_seg: list[dict] = []

            class SegModel:
                def generate(self, path, language=None):
                    return types.SimpleNamespace(
                        text="你好 世界",
                        language="Chinese",
                        segments=[
                            {"start": 0.0, "end": 1.2, "text": "你好"},
                            {"start": 1.2, "end": 2.5, "text": "世界"},
                        ],
                    )

            with mock.patch.object(
                self.mod, "prepared_audio_wav", lambda p, target_sr=16000: _noop_ctx(p)
            ):
                res = self.mod.run_asr(
                    backend="mlx",
                    model_dir=model_dir,
                    audio_path=str(audio_path),
                    language="auto",
                    device="auto",
                    mlx_loader=lambda d: SegModel(),
                    emit_fn=events_seg.append,
                )
            self.assertTrue(res["has_timestamps"])
            self.assertEqual(len(res["segments"]), 2)
            self.assertEqual(res["device_used"], "mlx")
            self.assertEqual(sum(1 for e in events_seg if e["event"] == "segment"), 2)

            events_plain: list[dict] = []

            class PlainModel:
                def generate(self, path, language=None):
                    return types.SimpleNamespace(text="没有时间戳", language="Chinese", segments=[])

            with mock.patch.object(
                self.mod, "prepared_audio_wav", lambda p, target_sr=16000: _noop_ctx(p)
            ):
                res2 = self.mod.run_asr(
                    backend="mlx",
                    model_dir=model_dir,
                    audio_path=str(audio_path),
                    language="Chinese",
                    device="auto",
                    mlx_loader=lambda d: PlainModel(),
                    emit_fn=events_plain.append,
                )
            self.assertFalse(res2["has_timestamps"])
            self.assertEqual(res2["text"], "没有时间戳")
            self.assertEqual(len(res2["segments"]), 1)

    def test_asr_torch_cuda_and_mps_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = self._make_model_dir(tmp, {"model_type": "qwen3_asr"})
            audio_path = Path(tmp) / "test.wav"
            audio_path.write_bytes(b"RIFFdemo")

            events: list[dict] = []
            calls: list[str] = []

            class FakeTorch:
                float32 = "fp32"
                bfloat16 = "bf16"
                float16 = "fp16"

                class cuda:
                    @staticmethod
                    def is_available():
                        return False

                class backends:
                    class mps:
                        @staticmethod
                        def is_available():
                            return True

            class FakeQwenASR:
                @staticmethod
                def from_pretrained(path, **kwargs):
                    dev = kwargs.get("device_map", "cpu")
                    calls.append(dev)
                    if dev == "mps":
                        raise RuntimeError("mps backend not supported op")
                    return FakeQwenASR()

                def transcribe(self, audio, language=None):
                    return [types.SimpleNamespace(text="回退成功", language="Chinese")]

            with mock.patch.object(
                self.mod, "prepared_audio_wav", lambda p, target_sr=16000: _noop_ctx(p)
            ):
                res = self.mod.run_asr(
                    backend="torch",
                    model_dir=model_dir,
                    audio_path=str(audio_path),
                    language="auto",
                    device="auto",
                    torch_mod=FakeTorch,
                    qwen_asr_cls=FakeQwenASR,
                    emit_fn=events.append,
                )

            self.assertEqual(res["device_used"], "cpu")
            self.assertEqual(res["text"], "回退成功")
            self.assertTrue(any(e["event"] == "warning" for e in events))

    def test_tts_custom_voice_voice_design_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = self._make_model_dir(tmp, {"model_type": "qwen3_tts", "tts_model_type": "base"})
            ref_audio = Path(tmp) / "ref.wav"
            ref_audio.write_bytes(b"RIFFref")
            out_wav = Path(tmp) / "out.wav"

            # 1) custom_voice 缺 speaker
            with self.assertRaisesRegex(ValueError, "音色"):
                self.mod.run_tts(
                    backend="torch",
                    model_dir=model_dir,
                    text="你好",
                    output_path=str(out_wav),
                    language="Chinese",
                    variant="custom_voice",
                    speaker="",
                )

            # 2) voice_design 缺 instruct
            with self.assertRaisesRegex(ValueError, "描述"):
                self.mod.run_tts(
                    backend="torch",
                    model_dir=model_dir,
                    text="你好",
                    output_path=str(out_wav),
                    language="Chinese",
                    variant="voice_design",
                    instruct="",
                )

            # 3) base 扩展名非法 / 超 50 MiB
            bad_ref = Path(tmp) / "ref.txt"
            bad_ref.write_text("x", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "参考音频"):
                self.mod.run_tts(
                    backend="torch",
                    model_dir=model_dir,
                    text="你好",
                    output_path=str(out_wav),
                    language="Chinese",
                    variant="base",
                    ref_audio=str(bad_ref),
                )
            with mock.patch("os.path.getsize", return_value=50 * 1024 * 1024 + 1):
                with self.assertRaisesRegex(ValueError, "50 MiB"):
                    self.mod.run_tts(
                        backend="torch",
                        model_dir=model_dir,
                        text="你好",
                        output_path=str(out_wav),
                        language="Chinese",
                        variant="base",
                        ref_audio=str(ref_audio),
                    )

            # 4) base 空 ref_text -> torch 分支 x_vector_only_mode=True 且 emit warning
            recorded_kwargs: dict = {}
            events: list[dict] = []

            class FakeTorch:
                float32 = "fp32"
                bfloat16 = "bf16"
                float16 = "fp16"

                class cuda:
                    @staticmethod
                    def is_available():
                        return False

            class FakeQwenTTS:
                @staticmethod
                def from_pretrained(path, **kwargs):
                    return FakeQwenTTS()

                def generate_voice_clone(self, **kwargs):
                    recorded_kwargs.update(kwargs)
                    return [[0.0, 0.1, -0.1, 0.2]], 24000

            class FakeSF:
                @staticmethod
                def write(path, data, sr):
                    Path(path).write_bytes(b"RIFFok")

            with mock.patch.object(
                self.mod, "prepared_audio_wav", lambda p, target_sr=24000: _noop_ctx(p)
            ):
                res = self.mod.run_tts(
                    backend="torch",
                    model_dir=model_dir,
                    text="克隆测试",
                    output_path=str(out_wav),
                    language="Chinese",
                    variant="base",
                    ref_audio=str(ref_audio),
                    ref_text="",
                    device="cpu",
                    torch_mod=FakeTorch,
                    qwen_tts_cls=FakeQwenTTS,
                    soundfile_mod=FakeSF,
                    emit_fn=events.append,
                )
            self.assertTrue(recorded_kwargs.get("x_vector_only_mode"))
            self.assertTrue(any(e["event"] == "warning" and "音色向量" in e["message"] for e in events))
            self.assertEqual(res["device_used"], "cpu")
            self.assertEqual(res["samples"], 4)

            # 5) mlx 分支若空 ref_text 抛错，翻译为中文提示
            class StrictMLXModel:
                def generate(self, **kwargs):
                    raise ValueError("ref_text is required for voice cloning")

            with mock.patch.object(
                self.mod, "prepared_audio_wav", lambda p, target_sr=24000: _noop_ctx(p)
            ):
                with self.assertRaisesRegex(RuntimeError, "参考文本"):
                    self.mod.run_tts(
                        backend="mlx",
                        model_dir=model_dir,
                        text="测试",
                        output_path=str(out_wav),
                        language="Chinese",
                        variant="base",
                        ref_audio=str(ref_audio),
                        ref_text="",
                        mlx_tts_loader=lambda d: StrictMLXModel(),
                        soundfile_mod=FakeSF,
                        emit_fn=lambda e: None,
                    )

            # 6) soundfile.write 失败清理半成品 WAV
            class BrokenSF:
                @staticmethod
                def write(path, data, sr):
                    Path(path).write_bytes(b"partial")
                    raise IOError("disk full")

            with mock.patch.object(
                self.mod, "prepared_audio_wav", lambda p, target_sr=24000: _noop_ctx(p)
            ):
                with self.assertRaises(IOError):
                    self.mod.run_tts(
                        backend="torch",
                        model_dir=model_dir,
                        text="失败清理",
                        output_path=str(out_wav),
                        language="Chinese",
                        variant="base",
                        ref_audio=str(ref_audio),
                        ref_text="hi",
                        device="cpu",
                        torch_mod=FakeTorch,
                        qwen_tts_cls=FakeQwenTTS,
                        soundfile_mod=BrokenSF,
                        emit_fn=lambda e: None,
                    )
            self.assertFalse(out_wav.exists())

    def test_sox_missing_error_translated(self) -> None:
        msg = self.mod.translate_runtime_error(RuntimeError("FileNotFoundError: [WinError 2] sox not found"))
        self.assertIn("sox", msg.lower())
        self.assertIn("音频", msg)

    def test_mlx_base_keeps_temp_ref_wav_until_lazy_generator_exhausted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = self._make_model_dir(tmp, {"model_type": "qwen3_tts", "tts_model_type": "base"})
            # 传入非 wav 文件触发真实临时文件生命周期
            ref_m4a = Path(tmp) / "ref.m4a"
            ref_m4a.write_bytes(b"fake-m4a")
            out_wav = Path(tmp) / "out.wav"

            class FakeFrame:
                def to_ndarray(self):
                    return [[10, 20, -10, -20]]

            class FakeStream:
                type = "audio"

            class FakeInContainer:
                def __init__(self) -> None:
                    self.streams = types.SimpleNamespace(audio=[FakeStream()])

                def decode(self, audio=0):
                    return [FakeFrame()]

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            flush_called = {"value": False}

            class FakeResampler:
                def __init__(self, **kwargs) -> None:
                    pass

                def resample(self, frame):
                    if frame is None:
                        flush_called["value"] = True
                        return [FakeFrame()]
                    return [FakeFrame()]

            fake_av = types.SimpleNamespace(
                open=lambda path, mode="r": FakeInContainer(),
                AudioResampler=FakeResampler,
            )

            seen_paths: list[str] = []
            exists_during_yield: list[bool] = []

            class LazyMLXModel:
                def generate(self, **kwargs):
                    ref_p = kwargs["ref_audio"]
                    seen_paths.append(ref_p)

                    def _gen():
                        exists_during_yield.append(os.path.isfile(ref_p))
                        yield types.SimpleNamespace(audio=[0.1, 0.2], sample_rate=24000)

                    return _gen()

            class FakeSF:
                @staticmethod
                def write(path, data, sr):
                    Path(path).write_bytes(b"RIFFok")

            with mock.patch.dict(sys.modules, {"av": fake_av}):
                self.mod.run_tts(
                    backend="mlx",
                    model_dir=model_dir,
                    text="惰性生成器测试",
                    output_path=str(out_wav),
                    language="Chinese",
                    variant="base",
                    ref_audio=str(ref_m4a),
                    ref_text="hi",
                    mlx_tts_loader=lambda d: LazyMLXModel(),
                    soundfile_mod=FakeSF,
                    emit_fn=lambda e: None,
                )

            self.assertTrue(flush_called["value"], "expected resampler.resample(None) flush")
            self.assertEqual(exists_during_yield, [True], "temp ref_wav must exist while lazy generator iterates")
            self.assertEqual(len(seen_paths), 1)
            self.assertFalse(os.path.exists(seen_paths[0]), "temp ref_wav must be cleaned up after generation")

    def test_tts_torch_oserror_falls_back_and_write_error_does_not_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = self._make_model_dir(tmp, {"model_type": "qwen3_tts", "tts_model_type": "custom_voice"})
            out_wav = Path(tmp) / "out.wav"

            class FakeTorch:
                float32 = "fp32"
                bfloat16 = "bf16"
                float16 = "fp16"

                class cuda:
                    @staticmethod
                    def is_available():
                        return True

            # 1) CUDA OSError 必须回退到 CPU
            tried_devs: list[str] = []

            class OSErrorOnCUDA:
                @staticmethod
                def from_pretrained(path, **kwargs):
                    dev = kwargs.get("device_map", "cpu")
                    tried_devs.append(dev)
                    if dev.startswith("cuda"):
                        raise OSError("cuda driver library missing")
                    return OSErrorOnCUDA()

                def generate_custom_voice(self, **kwargs):
                    return [[0.0, 0.1]], 24000

            class FakeSF:
                @staticmethod
                def write(path, data, sr):
                    Path(path).write_bytes(b"RIFFok")

            res = self.mod.run_tts(
                backend="torch",
                model_dir=model_dir,
                text="回退测试",
                output_path=str(out_wav),
                language="Chinese",
                variant="custom_voice",
                speaker="Vivian",
                device="auto",
                torch_mod=FakeTorch,
                qwen_tts_cls=OSErrorOnCUDA,
                soundfile_mod=FakeSF,
                emit_fn=lambda e: None,
            )
            self.assertEqual(res["device_used"], "cpu")
            self.assertEqual(tried_devs, ["cuda:0", "cpu"])

            # 2) soundfile.write 抛 RuntimeError 不得触发 CPU 重跑合成
            synth_calls = 0

            class CountingTTS:
                @staticmethod
                def from_pretrained(path, **kwargs):
                    return CountingTTS()

                def generate_custom_voice(self, **kwargs):
                    nonlocal synth_calls
                    synth_calls += 1
                    return [[0.0, 0.1]], 24000

            class RuntimeErrSF:
                @staticmethod
                def write(path, data, sr):
                    Path(path).write_bytes(b"partial")
                    raise RuntimeError("libsndfile write failed")

            with self.assertRaisesRegex(RuntimeError, "libsndfile"):
                self.mod.run_tts(
                    backend="torch",
                    model_dir=model_dir,
                    text="不重跑测试",
                    output_path=str(out_wav),
                    language="Chinese",
                    variant="custom_voice",
                    speaker="Vivian",
                    device="auto",
                    torch_mod=FakeTorch,
                    qwen_tts_cls=CountingTTS,
                    soundfile_mod=RuntimeErrSF,
                    emit_fn=lambda e: None,
                )
            self.assertEqual(synth_calls, 1, "write failure must not rerun synthesis on CPU")
            self.assertFalse(out_wav.exists())


class _noop_ctx:
    def __init__(self, path: str) -> None:
        self._path = path

    def __enter__(self) -> str:
        return self._path

    def __exit__(self, *args) -> bool:
        return False


if __name__ == "__main__":
    unittest.main()
