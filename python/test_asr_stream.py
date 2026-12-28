"""asr_stream_core.py 以及 asr_helper/qwen_audio_helper stream 子命令的纯标准库单元测试。"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import queue
import struct
import sys
import threading
import unittest
from pathlib import Path
from typing import Iterator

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


def _pcm_chunk(ms: int, amplitude: int = 0, sample_rate: int = 16000) -> bytes:
    n = int(sample_rate * ms / 1000)
    return struct.pack(f"<{n}h", *([amplitude] * n))


def _audio_cmd(pcm: bytes, sample_rate: int = 16000) -> str:
    return json.dumps({
        "cmd": "audio",
        "pcm_b64": base64.b64encode(pcm).decode("ascii"),
        "sample_rate": sample_rate,
    })


def _stop_cmd() -> str:
    return json.dumps({"cmd": "stop"})


class TestASRStreamCore(unittest.TestCase):
    def setUp(self) -> None:
        self.core = _load_module("asr_stream_core_test_mod", "asr_stream_core.py")

    def test_vad_finalize_and_preroll(self) -> None:
        events: list[dict] = []
        lines = [
            _audio_cmd(_pcm_chunk(250, 0)),
            _audio_cmd(_pcm_chunk(250, 0)),
            _audio_cmd(_pcm_chunk(500, 6000)),
            _audio_cmd(_pcm_chunk(500, 0)),
            _audio_cmd(_pcm_chunk(500, 0)),
        ]
        res = self.core.run_stream_loop(
            iter(lines),
            lambda pcm: ("你好世界", "zh"),
            events.append,
            device_used="cpu",
            partial_interval_ms=5000,
        )
        segs = [e for e in events if e.get("event") == "segment"]
        self.assertEqual(len(segs), 1)
        self.assertAlmostEqual(segs[0]["start"], 0.25, places=2)
        self.assertGreaterEqual(segs[0]["end"], 1.0)
        self.assertEqual(segs[0]["text"], "你好世界")
        self.assertTrue(res["has_timestamps"])
        self.assertEqual(res["language"], "zh")
        self.assertEqual(events[-1]["event"], "done")
        self.assertTrue(events[-1]["has_timestamps"])

    def test_short_noise_ignored(self) -> None:
        events: list[dict] = []
        calls = 0

        def fake_tx(pcm: bytes):
            nonlocal calls
            calls += 1
            return ("误触", "zh")

        lines = [
            _audio_cmd(_pcm_chunk(100, 8000)),
            _audio_cmd(_pcm_chunk(1000, 0)),
            _stop_cmd(),
        ]
        res = self.core.run_stream_loop(iter(lines), fake_tx, events.append, partial_interval_ms=800)
        self.assertEqual(calls, 0)
        self.assertEqual([e for e in events if e.get("event") == "segment"], [])
        self.assertEqual(res["text"], "")
        self.assertTrue(res["has_timestamps"])

    def test_max_utterance_force_split(self) -> None:
        events: list[dict] = []
        calls: list[int] = []

        def fake_tx(pcm: bytes):
            calls.append(len(pcm))
            return (f"段{len(calls)}", "zh")

        # 连续 16 秒人声（分片每片 500ms）
        lines = [_audio_cmd(_pcm_chunk(500, 6000)) for _ in range(32)]
        res = self.core.run_stream_loop(
            iter(lines),
            fake_tx,
            events.append,
            partial_interval_ms=60000,
            max_utterance_s=15.0,
        )
        segs = [e for e in events if e.get("event") == "segment"]
        self.assertGreaterEqual(len(segs), 2)
        self.assertLessEqual(segs[0]["end"] - segs[0]["start"], 15.5)
        self.assertEqual(len(res["segments"]), len(segs))

    def test_stop_and_eof_flush_tail(self) -> None:
        for with_stop in (True, False):
            events: list[dict] = []
            lines = [_audio_cmd(_pcm_chunk(400, 6000))]
            if with_stop:
                lines.append(_stop_cmd())
            res = self.core.run_stream_loop(
                iter(lines),
                lambda pcm: ("尾句", "zh"),
                events.append,
                partial_interval_ms=5000,
            )
            segs = [e for e in events if e.get("event") == "segment"]
            self.assertEqual(len(segs), 1, f"with_stop={with_stop}")
            self.assertEqual(res["text"], "尾句")

    def test_partial_coalescing_and_finalize_priority(self) -> None:
        events: list[dict] = []
        first_entered = threading.Event()
        release_first = threading.Event()
        call_sizes: list[int] = []
        q: queue.Queue[str | None] = queue.Queue()

        def line_iter() -> Iterator[str]:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item

        def fake_tx(pcm: bytes):
            call_sizes.append(len(pcm))
            if len(call_sizes) == 1:
                first_entered.set()
                release_first.wait(timeout=3.0)
                return ("草稿1", "zh")
            return (f"文本-{len(pcm)}", "zh")

        res_box: dict = {}

        def runner():
            res_box["res"] = self.core.run_stream_loop(
                line_iter(),
                fake_tx,
                events.append,
                partial_interval_ms=200,
            )

        t = threading.Thread(target=runner, daemon=True)
        t.start()

        # 触发第一次 partial 并阻塞 worker
        q.put(_audio_cmd(_pcm_chunk(300, 6000)))
        self.assertTrue(first_entered.wait(timeout=2.0), "first partial did not start")

        # 阻塞期间连续推入 4 段 partial 与 1 次静音定稿（应覆盖中间 partial 并优先定稿）
        for _ in range(4):
            q.put(_audio_cmd(_pcm_chunk(250, 6000)))
        q.put(_audio_cmd(_pcm_chunk(1000, 0)))
        q.put(_stop_cmd())
        q.put(None)

        # 等读取线程处理完队列，再释放首次推理
        threading.Event().wait(0.1)
        release_first.set()
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())

        segs = [e for e in events if e.get("event") == "segment"]
        self.assertEqual(len(segs), 1)
        # 仅应执行首次 partial + 定稿 segment，中间 4 次 partial 被单槽合并且定稿时清槽
        self.assertEqual(len(call_sizes), 2)
        self.assertIn("res", res_box)

    def test_invalid_frames_rejected_safely(self) -> None:
        events: list[dict] = []
        oversized = bytes(self.core.MAX_PCM_CHUNK_BYTES + 2)
        lines = [
            "not json",
            _audio_cmd(_pcm_chunk(200, 5000), sample_rate=48000),
            json.dumps({"cmd": "audio", "pcm_b64": base64.b64encode(b"\x00\x01\x02").decode("ascii"), "sample_rate": 16000}),
            _audio_cmd(oversized, sample_rate=16000),
            json.dumps({"cmd": "audio", "pcm_b64": "!!!bad-base64!!!", "sample_rate": 16000}),
            _audio_cmd(_pcm_chunk(400, 6000), sample_rate=16000),
            _stop_cmd(),
        ]
        res = self.core.run_stream_loop(
            iter(lines),
            lambda pcm: ("恢复正常", "zh"),
            events.append,
            partial_interval_ms=5000,
        )
        warnings = [e for e in events if e.get("event") == "warning"]
        self.assertGreaterEqual(len(warnings), 5)
        self.assertEqual(res["text"], "恢复正常")

    def test_partial_error_does_not_kill_session(self) -> None:
        events: list[dict] = []
        calls = 0

        def flaky_tx(pcm: bytes):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("partial boom")
            return ("最终句子", "zh")

        q: queue.Queue[str | None] = queue.Queue()

        def line_iter() -> Iterator[str]:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item

        t_res: dict = {}
        t = threading.Thread(
            target=lambda: t_res.setdefault("res", self.core.run_stream_loop(
                line_iter(),
                flaky_tx,
                events.append,
                partial_interval_ms=200,
            )),
            daemon=True,
        )
        t.start()

        q.put(_audio_cmd(_pcm_chunk(300, 6000)))
        threading.Event().wait(0.15)
        q.put(_audio_cmd(_pcm_chunk(1000, 0)))
        q.put(_stop_cmd())
        q.put(None)
        t.join(timeout=3.0)

        warnings = [e for e in events if e.get("event") == "warning"]
        segs = [e for e in events if e.get("event") == "segment"]
        self.assertGreaterEqual(len(warnings), 1)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]["text"], "最终句子")

    def test_write_pcm16_wav_cleans_up_on_error(self) -> None:
        captured_path = ""
        with self.assertRaises(RuntimeError):
            with self.core.write_pcm16_wav(_pcm_chunk(200, 2000), sample_rate=16000) as wav_path:
                captured_path = wav_path
                self.assertTrue(os.path.exists(wav_path))
                self.assertGreater(os.path.getsize(wav_path), 44)
                raise RuntimeError("boom")
        self.assertTrue(captured_path)
        self.assertFalse(os.path.exists(captured_path))

    def test_stream_core_first_warning_not_suppressed_at_low_monotonic(self) -> None:
        from unittest import mock

        events: list[dict] = []
        lines = [_audio_cmd(_pcm_chunk(300, 6000)), _audio_cmd(_pcm_chunk(1000, 0)), _stop_cmd()]
        with mock.patch.object(self.core.time, "monotonic", return_value=0.5):
            def fail_tx(pcm: bytes):
                raise RuntimeError("boom")

            self.core.run_stream_loop(iter(lines), fail_tx, events.append, partial_interval_ms=5000)
        self.assertTrue(any(e.get("event") == "warning" for e in events))

    def test_stream_core_skips_stale_partial_when_stopping(self) -> None:
        events: list[dict] = []
        first_entered = threading.Event()
        release_first = threading.Event()
        calls = 0
        q: queue.Queue[str | None] = queue.Queue()

        def line_iter() -> Iterator[str]:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item

        def fake_tx(pcm: bytes):
            nonlocal calls
            calls += 1
            if calls == 1:
                first_entered.set()
                release_first.wait(timeout=3.0)
                return ("草稿1", "zh")
            return ("不应执行的过期草稿", "zh")

        t = threading.Thread(
            target=lambda: self.core.run_stream_loop(line_iter(), fake_tx, events.append, partial_interval_ms=200),
            daemon=True,
        )
        t.start()
        q.put(_audio_cmd(_pcm_chunk(300, 6000)))
        self.assertTrue(first_entered.wait(timeout=2.0))
        # 再推入 partial 触发音频，但紧接着 send stop 且 finalize_queue 为空时（假设短于 min_speech 或已被清空）
        # 这里用 300ms 语音触发 partial，再直接用 150ms 短静音 + stop 会让整句进 finalize；
        # 因此先用 900ms 静音结束前句，再只 push 一段 100ms 噪声？改用 min_speech_ms=500：
        q.put(_audio_cmd(_pcm_chunk(300, 6000)))
        q.put(_stop_cmd())
        q.put(None)
        threading.Event().wait(0.08)
        release_first.set()
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())
        # 应只跑 first partial + final segment（2 次）；不能在 stopping=True 后多跑过期 partial（3 次）
        self.assertEqual(calls, 2)


class TestASRStreamHelpers(unittest.TestCase):
    def test_asr_helper_stream_first_infer_cuda_fallback(self) -> None:
        asr_mod = _load_module("asr_helper_stream_fallback_mod", "asr_helper.py")
        events: list[dict] = []
        created: list[str] = []

        class FakeSeg:
            text = "回退成功"

        class FakeInfo:
            language = "zh"

        class FakeWhisperModel:
            def __init__(self, model_name, device="cpu", compute_type="int8", **kwargs):
                self.device = device
                created.append(device)

            def transcribe(self, audio_path, language=None, vad_filter=False, **kwargs):
                if self.device == "cuda":
                    raise RuntimeError("Could not locate cudnn_ops64_9.dll")
                return [FakeSeg()], FakeInfo()

        lines = [_audio_cmd(_pcm_chunk(400, 6000)), _audio_cmd(_pcm_chunk(1000, 0)), _stop_cmd()]
        res = asr_mod.run_stream(
            model_name="small",
            language="auto",
            device="auto",
            cache_dir="",
            model_cls=FakeWhisperModel,
            stdin_iter=iter(lines),
            emit_fn=events.append,
        )
        self.assertEqual(created, ["cuda", "cpu"])
        self.assertTrue(any(e["event"] == "warning" and "CPU" in e["message"] for e in events))
        self.assertEqual(res["device_used"], "cpu")
        self.assertEqual(res["text"], "回退成功")

    def test_qwen_audio_helper_stream_torch_first_infer_fallback(self) -> None:
        qwen_mod = _load_module("qwen_audio_stream_fallback_mod", "qwen_audio_helper.py")
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text('{"model_type":"qwen3_asr"}', encoding="utf-8")
            events: list[dict] = []
            loaded_devs: list[str] = []

            class FakeItem:
                text = "Qwen回退成功"
                language = "Chinese"

            class FakeTorchModel:
                def __init__(self, dev: str) -> None:
                    self.dev = dev

                def transcribe(self, audio="", language=None):
                    if self.dev == "cuda":
                        raise RuntimeError("CUDA error: no kernel image is available")
                    return [FakeItem()]

            class FakeQwenASRCls:
                @staticmethod
                def from_pretrained(model_dir: str, device_map="cpu", **kwargs):
                    loaded_devs.append(device_map)
                    return FakeTorchModel(device_map)

            class FakeCUDA:
                @staticmethod
                def is_available() -> bool:
                    return True

            class FakeMPS:
                @staticmethod
                def is_available() -> bool:
                    return False

            class FakeBackends:
                mps = FakeMPS()

            class FakeTorch:
                cuda = FakeCUDA()
                backends = FakeBackends()
                float32 = "float32"
                bfloat16 = "bfloat16"

            lines = [_audio_cmd(_pcm_chunk(400, 6000)), _audio_cmd(_pcm_chunk(1000, 0)), _stop_cmd()]
            res = qwen_mod.run_asr_stream(
                backend="torch",
                model_dir=tmp,
                language="auto",
                device="auto",
                torch_mod=FakeTorch(),
                qwen_asr_cls=FakeQwenASRCls,
                stdin_iter=iter(lines),
                emit_fn=events.append,
            )
            self.assertEqual(loaded_devs, ["cuda", "cpu"])
            self.assertTrue(any(e["event"] == "warning" and "CPU" in e["message"] for e in events))
            self.assertEqual(res["device_used"], "cpu")
            self.assertEqual(res["text"], "Qwen回退成功")
    def test_asr_helper_stream_ready_partial_segment_done(self) -> None:
        asr_mod = _load_module("asr_helper_stream_test_mod", "asr_helper.py")
        events: list[dict] = []
        created: list[tuple[str, str]] = []
        seen_wavs: list[str] = []

        class FakeSeg:
            def __init__(self, text: str) -> None:
                self.text = text

        class FakeInfo:
            language = "zh"

        class FakeWhisperModel:
            def __init__(self, model_name, device="cpu", compute_type="int8", download_root=None, **kwargs):
                created.append((device, compute_type))
                if device == "cuda":
                    raise RuntimeError("Could not locate cudnn_ops64_9.dll")

            def transcribe(self, audio_path, language=None, vad_filter=False, **kwargs):
                seen_wavs.append(audio_path)
                self.last_vad = vad_filter
                if not os.path.exists(audio_path):
                    raise AssertionError("temp wav missing during transcribe")
                return [FakeSeg("实时"), FakeSeg("转写")], FakeInfo()

        lines = [
            _audio_cmd(_pcm_chunk(400, 6000)),
            _audio_cmd(_pcm_chunk(1000, 0)),
            _stop_cmd(),
        ]
        res = asr_mod.run_stream(
            model_name="small",
            language="auto",
            device="auto",
            cache_dir="",
            model_cls=FakeWhisperModel,
            stdin_iter=iter(lines),
            emit_fn=events.append,
        )
        self.assertEqual(created, [("cuda", "float16"), ("cpu", "int8")])
        self.assertEqual(len(seen_wavs), 1)
        self.assertFalse(os.path.exists(seen_wavs[0]))
        event_names = [e["event"] for e in events]
        self.assertIn("warning", event_names)
        self.assertLess(event_names.index("ready"), event_names.index("segment"))
        self.assertEqual(event_names[-1], "done")
        self.assertTrue(res["has_timestamps"])
        self.assertEqual(res["device_used"], "cpu")
        self.assertEqual(res["text"], "实时 转写")

    def test_qwen_audio_helper_stream_mlx_and_torch(self) -> None:
        qwen_mod = _load_module("qwen_audio_stream_test_mod", "qwen_audio_helper.py")
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text('{"model_type":"qwen3_asr"}', encoding="utf-8")
            # 1) MLX 分支：只加载一次模型、不调 av、临时 wav 清理
            events_mlx: list[dict] = []
            mlx_loads = 0
            mlx_wavs: list[str] = []

            class FakeMLXRes:
                text = "你好MLX"
                language = "Chinese"

            class FakeMLXModel:
                def generate(self, wav_path, **kwargs):
                    mlx_wavs.append(wav_path)
                    if not os.path.exists(wav_path):
                        raise AssertionError("temp wav missing in mlx generate")
                    return FakeMLXRes()

            def fake_mlx_loader(path: str):
                nonlocal mlx_loads
                mlx_loads += 1
                return FakeMLXModel()

            lines = [
                _audio_cmd(_pcm_chunk(400, 6000)),
                _audio_cmd(_pcm_chunk(1000, 0)),
                _stop_cmd(),
            ]
            from unittest import mock

            with mock.patch.object(qwen_mod, "prepared_audio_wav", side_effect=AssertionError("stream must not use av")):
                res_mlx = qwen_mod.run_asr_stream(
                    backend="mlx",
                    model_dir=tmp,
                    language="auto",
                    device="auto",
                    mlx_stt_loader=fake_mlx_loader,
                    stdin_iter=iter(lines),
                    emit_fn=events_mlx.append,
                )
            self.assertEqual(mlx_loads, 1)
            self.assertEqual(len(mlx_wavs), 1)
            self.assertFalse(os.path.exists(mlx_wavs[0]))
            mlx_names = [e["event"] for e in events_mlx]
            self.assertLess(mlx_names.index("ready"), mlx_names.index("segment"))
            self.assertEqual(mlx_names[-1], "done")
            self.assertTrue(res_mlx["has_timestamps"])
            self.assertEqual(res_mlx["device_used"], "mlx")
            self.assertEqual(res_mlx["text"], "你好MLX")

            # 2) Torch 分支：只加载一次模型、异常后临时 wav 也删除
            events_torch: list[dict] = []
            torch_loads = 0
            torch_wavs: list[str] = []

            class FakeTorchItem:
                text = "你好Torch"
                language = "Chinese"

            class FakeTorchModel:
                def transcribe(self, audio="", language=None):
                    torch_wavs.append(audio)
                    if not os.path.exists(audio):
                        raise AssertionError("temp wav missing in torch transcribe")
                    return [FakeTorchItem()]

            class FakeQwenASRCls:
                @staticmethod
                def from_pretrained(model_dir: str, **kwargs):
                    nonlocal torch_loads
                    torch_loads += 1
                    return FakeTorchModel()

            class FakeCUDA:
                @staticmethod
                def is_available() -> bool:
                    return False

            class FakeMPS:
                @staticmethod
                def is_available() -> bool:
                    return False

            class FakeBackends:
                mps = FakeMPS()

            class FakeTorch:
                cuda = FakeCUDA()
                backends = FakeBackends()
                float32 = "float32"
                bfloat16 = "bfloat16"

            with mock.patch.object(qwen_mod, "prepared_audio_wav", side_effect=AssertionError("stream must not use av")):
                res_torch = qwen_mod.run_asr_stream(
                    backend="torch",
                    model_dir=tmp,
                    language="auto",
                    device="auto",
                    torch_mod=FakeTorch(),
                    qwen_asr_cls=FakeQwenASRCls,
                    stdin_iter=iter(lines),
                    emit_fn=events_torch.append,
                )
            self.assertEqual(torch_loads, 1)
            self.assertEqual(len(torch_wavs), 1)
            self.assertFalse(os.path.exists(torch_wavs[0]))
            t_names = [e["event"] for e in events_torch]
            self.assertLess(t_names.index("ready"), t_names.index("segment"))
            self.assertEqual(t_names[-1], "done")
            self.assertEqual(res_torch["device_used"], "cpu")
            self.assertEqual(res_torch["text"], "你好Torch")


if __name__ == "__main__":
    unittest.main()
