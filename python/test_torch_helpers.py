"""PyTorch 后端辅助脚本的纯逻辑与 Mock 单元测试（无需 GPU 或 torch 环境）。"""

import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)


class _FakeTokenizer:
    """简易分词器桩：按空格与字符边界确定性编码，支持可选 chat_template。"""

    def __init__(self, chat_template=None):
        self.chat_template = chat_template
        self.pad_token_id = 0
        self.eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        if not self.chat_template:
            raise ValueError("no template")
        lines = [f"<|{m['role']}|>{m['content']}<|end|>" for m in messages]
        if add_generation_prompt:
            lines.append("<|assistant|>")
        rendered = "".join(lines)
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered

    def encode(self, text, add_special_tokens=True):
        # 将每个字符映射为一个稳定的正整数 ID，便于精确验证 prompt mask 边界。
        ids = [ord(ch) + 10 for ch in text]
        if add_special_tokens:
            return [1] + ids
        return ids


class RuntimeProbeTests(unittest.TestCase):
    def test_skips_torch_import_when_metadata_absent(self):
        import runtime_probe

        buf = io.StringIO()
        real_import = __import__

        def _guard_import(name, *args, **kwargs):
            if name == "torch" or name == "torch_directml":
                raise AssertionError(f"未安装 torch 时不应导入 {name}")
            return real_import(name, *args, **kwargs)

        with (
            mock.patch.object(runtime_probe, "_pkg_version", return_value=""),
            mock.patch("builtins.__import__", side_effect=_guard_import),
            mock.patch.object(sys, "stdout", buf),
        ):
            runtime_probe.main()

        payload = json.loads(buf.getvalue().strip())
        self.assertEqual(payload["torch_version"], "")
        self.assertIs(payload["cuda_available"], False)
        self.assertIs(payload["xpu_available"], False)
        self.assertIs(payload["dml_available"], False)
        self.assertEqual(payload["rocm_version"], "")
        self.assertEqual(payload["bitsandbytes_version"], "")
        self.assertEqual(payload["peft_version"], "")
        self.assertEqual(payload["trl_version"], "")
        self.assertEqual(payload["gguf_version"], "")
        self.assertEqual(payload["device_name"], "")
        self.assertEqual(payload["backend_error"], "")

    def test_reports_rocm_and_device_name_when_torch_installed(self):
        import runtime_probe

        fake_torch = types.ModuleType("torch")
        fake_torch.version = types.SimpleNamespace(hip="6.2.41133")
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx=0: "AMD Radeon RX 7900 XTX",
        )
        fake_torch.xpu = types.SimpleNamespace(is_available=lambda: False)

        versions = {
            "torch": "2.5.1+rocm6.2",
            "peft": "0.14.0",
            "trl": "0.13.0",
            "gguf": "0.10.0",
        }
        with (
            mock.patch.object(runtime_probe, "_pkg_version", side_effect=lambda k: versions.get(k, "")),
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            info = runtime_probe.probe_torch_backend()

        self.assertTrue(info["cuda_available"])
        self.assertFalse(info["xpu_available"])
        self.assertFalse(info["dml_available"])
        self.assertEqual(info["rocm_version"], "6.2.41133")
        self.assertEqual(info["device_name"], "AMD Radeon RX 7900 XTX")
        self.assertEqual(info["backend_error"], "")

    def test_reports_directml_when_available(self):
        import runtime_probe

        fake_torch = types.ModuleType("torch")
        fake_torch.version = types.SimpleNamespace(hip=None)
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.xpu = types.SimpleNamespace(is_available=lambda: False)

        fake_dml = types.ModuleType("torch_directml")
        fake_dml.is_available = lambda: True
        fake_dml.device_name = lambda idx=0: "AMD Radeon RX 6600"

        with (
            mock.patch.object(
                runtime_probe,
                "_pkg_version",
                side_effect=lambda k: "2.4.1" if k == "torch" else ("0.2.5" if k == "torch-directml" else ""),
            ),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "torch_directml": fake_dml}),
        ):
            info = runtime_probe.probe_torch_backend()

        self.assertFalse(info["cuda_available"])
        self.assertTrue(info["dml_available"])
        self.assertEqual(info["device_name"], "AMD Radeon RX 6600")
        self.assertEqual(info["backend_error"], "")


class TorchTrainHelperTests(unittest.TestCase):
    def test_resolve_dtype(self):
        import torch_train_helper as th

        self.assertEqual(th.resolve_dtype("directml", "bf16"), "fp16")
        self.assertEqual(th.resolve_dtype("directml", "auto"), "fp16")
        self.assertEqual(th.resolve_dtype("directml", "fp16"), "fp16")
        self.assertEqual(th.resolve_dtype("directml", "fp32"), "fp32")

        for req in ("auto", "fp16", "bf16", "fp32"):
            self.assertEqual(th.resolve_dtype("cpu", req), "fp32")

        for prov in ("cuda", "xpu", "rocm"):
            self.assertEqual(th.resolve_dtype(prov, "fp32"), "fp32")
            self.assertEqual(th.resolve_dtype(prov, "fp16"), "fp16")
            self.assertEqual(th.resolve_dtype(prov, "bf16"), "bf16")
            self.assertEqual(th.resolve_dtype(prov, "auto"), "bf16")

        self.assertEqual(th.resolve_dtype("cuda", "auto", bf16_supported=False), "fp16")
        with self.assertRaises(ValueError):
            th.resolve_dtype("cuda", "int8")

    def test_resolve_lora_target_modules_and_layers(self):
        import torch_train_helper as th

        default_mods = th.resolve_lora_target_modules(0)
        self.assertIn("q_proj", default_mods)
        self.assertIn("down_proj", default_mods)

        filtered = th.resolve_lora_target_modules(8, available_modules=["q_proj", "v_proj", "lm_head"])
        self.assertEqual(filtered, ["q_proj", "v_proj"])

        gpt2_mods = th.resolve_lora_target_modules(8, available_modules=["c_attn", "c_proj", "ln_1"])
        self.assertEqual(gpt2_mods, ["c_attn", "c_proj"])

        self.assertIsNone(th.resolve_layers_to_transform(0, 32))
        self.assertIsNone(th.resolve_layers_to_transform(-1, 32))
        self.assertIsNone(th.resolve_layers_to_transform(32, 32))
        self.assertEqual(th.resolve_layers_to_transform(4, 12), [8, 9, 10, 11])

    def test_format_sample_for_sft_all_schemas_and_bom(self):
        import torch_train_helper as th

        tok_tpl = _FakeTokenizer(chat_template="fake")
        tok_plain = _FakeTokenizer(chat_template=None)

        # 1. messages schema + mask_prompt
        msg_obj = {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
            ]
        }
        full = th.format_sample_for_sft(msg_obj, tok_tpl, max_seq_length=256, mask_prompt=False)
        self.assertEqual(full["input_ids"], full["labels"])
        self.assertEqual(len(full["attention_mask"]), len(full["input_ids"]))

        masked = th.format_sample_for_sft(msg_obj, tok_tpl, max_seq_length=256, mask_prompt=True)
        self.assertTrue(masked["labels"][0] == -100)
        self.assertTrue(any(v != -100 for v in masked["labels"]))
        prefix_text = "<|user|>hi<|end|><|assistant|>"
        self.assertEqual(masked["labels"][: len(prefix_text)], [-100] * len(prefix_text))
        self.assertEqual(masked["labels"][len(prefix_text) :], masked["input_ids"][len(prefix_text) :])

        # fallback without chat_template
        plain_sample = th.format_sample_for_sft(msg_obj, tok_plain, max_seq_length=256, mask_prompt=True)
        self.assertTrue(any(v == -100 for v in plain_sample["labels"]))
        self.assertTrue(any(v != -100 for v in plain_sample["labels"]))

        # 2. text schema + truncation
        txt_sample = th.format_sample_for_sft({"text": "abcdefghij"}, tok_plain, max_seq_length=5)
        self.assertEqual(len(txt_sample["input_ids"]), 5)
        self.assertEqual(len(txt_sample["labels"]), 5)
        self.assertEqual(len(txt_sample["attention_mask"]), 5)

        # 3. prompt + completion schema + mask_prompt
        pc_sample = th.format_sample_for_sft(
            {"prompt": "Q:", "completion": "ANS"},
            tok_plain,
            max_seq_length=64,
            mask_prompt=True,
        )
        # encode("Q:", add_special_tokens=True) -> [1, ord('Q')+10, ord(':')+10] (length 3)
        self.assertEqual(pc_sample["labels"][:3], [-100, -100, -100])
        self.assertEqual(pc_sample["labels"][3:], pc_sample["input_ids"][3:])

        # 4. UTF-8-SIG BOM tolerance
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "train.jsonl")
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write("\n")
                f.write(json.dumps({"text": "hello"}, ensure_ascii=False) + "\n")
            rows = th.load_jsonl_rows(p)
            self.assertEqual(rows, [{"text": "hello"}])

        # 5. invalid schema
        with self.assertRaises(ValueError):
            th.format_sample_for_sft({"foo": "bar"}, tok_plain)

    def test_emit_event_schema(self):
        import torch_train_helper as th

        buf = io.StringIO()
        with mock.patch.object(th, "_REAL_STDOUT", buf):
            th.emit_event(
                "metric",
                split="train",
                step=10,
                loss=1.234,
                lr=2e-5,
                it_per_sec=1.5,
                tok_per_sec=120.5,
                peak_mem_gb=4.25,
            )

        raw = buf.getvalue()
        self.assertTrue(raw.endswith("\n"))
        self.assertEqual(len(raw.strip().splitlines()), 1)
        payload = json.loads(raw)
        self.assertEqual(payload["event"], "metric")
        self.assertEqual(payload["split"], "train")
        self.assertEqual(payload["step"], 10)
        self.assertAlmostEqual(payload["loss"], 1.234)
        self.assertAlmostEqual(payload["lr"], 2e-5)
        self.assertAlmostEqual(payload["it_per_sec"], 1.5)
        self.assertAlmostEqual(payload["tok_per_sec"], 120.5)
        self.assertAlmostEqual(payload["peak_mem_gb"], 4.25)

    def test_validate_provider_options(self):
        import torch_train_helper as th

        for prov in ("directml", "cpu"):
            for mode in ("qlora", "dora"):
                with self.assertRaises(ValueError) as ctx:
                    th.validate_provider_options({"provider": prov, "mode": mode})
                self.assertIn("不支持", str(ctx.exception))

        for prov in ("xpu", "rocm"):
            with self.assertRaises(ValueError) as ctx:
                th.validate_provider_options({"provider": prov, "mode": "dora"})
            self.assertIn("不支持", str(ctx.exception))

        th.validate_provider_options({"provider": "directml", "mode": "lora"})
        th.validate_provider_options({"provider": "cpu", "mode": "lora"})
        th.validate_provider_options({"provider": "cuda", "mode": "qlora"})
        th.validate_provider_options({"provider": "cuda", "mode": "dora"})
        th.validate_provider_options({"provider": "cuda", "mode": "lora"})

    def test_is_dml_dtype_error(self):
        import torch_train_helper as th

        self.assertTrue(th.is_dml_dtype_error(RuntimeError("Half precision not implemented for DML")))
        self.assertTrue(th.is_dml_dtype_error(RuntimeError("float16 unsupported operator")))
        self.assertFalse(th.is_dml_dtype_error(RuntimeError("out of memory")))

    def test_resume_validation_and_fork_resume_plan(self):
        import torch_train_helper as th

        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = os.path.join(tmp, "does-not-exist")
            with self.assertRaises(ValueError) as ctx:
                th.validate_resume_checkpoint(missing_dir)
            self.assertIn("不存在", str(ctx.exception))

            incomplete_dir = os.path.join(tmp, "incomplete")
            os.makedirs(incomplete_dir)
            with open(os.path.join(incomplete_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            with self.assertRaises(ValueError) as ctx:
                th.validate_resume_checkpoint(incomplete_dir)
            self.assertIn("缺少必要文件", str(ctx.exception))

            valid_dir = os.path.join(tmp, "step-200")
            os.makedirs(valid_dir)
            with open(os.path.join(valid_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            with open(os.path.join(valid_dir, "adapter_model.safetensors"), "wb") as f:
                f.write(b"ok")

            # fork-resume 语义：即使父目录名为 step-200 且 iters=50，仍从 step=1 起执行 50 步。
            start_step, end_step = th.resolve_resume_plan(valid_dir, 50)
            self.assertEqual((start_step, end_step), (0, 50))

            with self.assertRaises(ValueError):
                th.resolve_resume_plan(valid_dir, 0)
            with self.assertRaises(ValueError):
                th.resolve_resume_plan(valid_dir, -5)

    def test_unified_bf16_detection(self):
        import compare_helper
        import torch_server_helper as ts
        import torch_train_helper as th

        # cuda/rocm 均读取 torch.cuda.is_bf16_supported()；xpu 无 API 时默认 True，返回 False 时为 False。
        torch_rocm_bf16 = types.SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            cuda=types.SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
            xpu=types.SimpleNamespace(is_available=lambda: True),
        )
        torch_no_bf16 = types.SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            cuda=types.SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: False),
            xpu=types.SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: False),
        )

        for mod in (th, compare_helper, ts):
            self.assertTrue(mod.detect_bf16_support(torch_rocm_bf16, "cuda"))
            self.assertTrue(mod.detect_bf16_support(torch_rocm_bf16, "rocm"))
            self.assertTrue(mod.detect_bf16_support(torch_rocm_bf16, "xpu"))
            self.assertFalse(mod.detect_bf16_support(torch_rocm_bf16, "directml"))
            self.assertFalse(mod.detect_bf16_support(torch_rocm_bf16, "cpu"))

            self.assertFalse(mod.detect_bf16_support(torch_no_bf16, "cuda"))
            self.assertFalse(mod.detect_bf16_support(torch_no_bf16, "rocm"))
            self.assertFalse(mod.detect_bf16_support(torch_no_bf16, "xpu"))

        self.assertEqual(compare_helper.resolve_torch_dtype(torch_rocm_bf16, "rocm"), "bf16")
        self.assertEqual(ts.resolve_torch_dtype(torch_rocm_bf16, "rocm"), "bf16")
        self.assertEqual(compare_helper.resolve_torch_dtype(torch_no_bf16, "rocm"), "fp16")
        self.assertEqual(ts.resolve_torch_dtype(torch_no_bf16, "rocm"), "fp16")
        self.assertEqual(compare_helper.resolve_torch_dtype(torch_rocm_bf16, "cpu"), "fp32")
        self.assertEqual(ts.resolve_torch_dtype(torch_rocm_bf16, "directml"), "fp16")

        self.assertEqual(th.resolve_dtype("rocm", "bf16", bf16_supported=False), "fp16")
        self.assertEqual(th.resolve_dtype("xpu", "bf16", bf16_supported=False), "fp16")

    def test_extract_runtime_int_options(self):
        import torch_train_helper as th

        self.assertEqual(
            th.extract_runtime_int_options({}),
            {"gpu_index": 0, "val_batches": 10, "seed": 42},
        )
        self.assertEqual(
            th.extract_runtime_int_options({"gpu_index": None, "val_batches": None, "seed": None}),
            {"gpu_index": 0, "val_batches": 10, "seed": 42},
        )
        self.assertEqual(
            th.extract_runtime_int_options({"gpu_index": -1, "val_batches": 0, "seed": 0}),
            {"gpu_index": 0, "val_batches": 0, "seed": 0},
        )
        self.assertEqual(
            th.extract_runtime_int_options({"gpu_index": 2, "val_batches": 5, "seed": 123}),
            {"gpu_index": 2, "val_batches": 5, "seed": 123},
        )


class TorchFuseHelperTests(unittest.TestCase):
    def test_normalize_fuse_dtype(self):
        import torch_fuse_helper as tfh

        self.assertEqual(tfh.normalize_fuse_dtype("fp16"), "fp16")
        self.assertEqual(tfh.normalize_fuse_dtype("float16"), "fp16")
        self.assertEqual(tfh.normalize_fuse_dtype("bf16"), "bf16")
        self.assertEqual(tfh.normalize_fuse_dtype("float32"), "fp32")
        with self.assertRaises(ValueError):
            tfh.normalize_fuse_dtype("fp8")

    def test_copy_extra_tokenizer_files(self):
        import torch_fuse_helper as tfh

        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            with open(os.path.join(src, "generation_config.json"), "w", encoding="utf-8") as f:
                f.write('{"eos_token_id": 2}')
            with open(os.path.join(src, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                f.write('{"from": "src"}')
            with open(os.path.join(dst, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                f.write('{"from": "dst"}')

            copied = tfh.copy_extra_tokenizer_files(src, dst)
            self.assertIn("generation_config.json", copied)
            self.assertNotIn("tokenizer_config.json", copied)
            with open(os.path.join(dst, "tokenizer_config.json"), "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f)["from"], "dst")


class CompareHelperTests(unittest.TestCase):
    def test_parser_supports_backend_provider_and_default_mlx(self):
        import compare_helper

        parser = compare_helper.build_parser()
        default_args = parser.parse_args(["--model", "/m", "--prompt", "hello"])
        self.assertEqual(default_args.backend, "mlx")
        self.assertEqual(default_args.gpu_index, 0)

        torch_args = parser.parse_args(
            [
                "--model",
                "/m",
                "--prompt",
                "hello",
                "--backend=torch",
                "--provider=directml",
                "--gpu-index=1",
            ]
        )
        self.assertEqual(torch_args.backend, "torch")
        self.assertEqual(torch_args.provider, "directml")
        self.assertEqual(torch_args.gpu_index, 1)


class TorchServerHelperTests(unittest.TestCase):
    def test_build_chat_prompt_and_sse_formatting(self):
        import torch_server_helper as ts

        messages = [
            {"role": "system", "content": "you are helpful"},
            {"role": "user", "content": "ping"},
        ]
        tok_tpl = _FakeTokenizer(chat_template="fake")
        rendered = ts.build_chat_prompt(tok_tpl, messages)
        self.assertEqual(
            rendered,
            "<|system|>you are helpful<|end|><|user|>ping<|end|><|assistant|>",
        )

        tok_plain = _FakeTokenizer(chat_template=None)
        fallback = ts.build_chat_prompt(tok_plain, messages)
        self.assertIn("system: you are helpful", fallback)
        self.assertIn("user: ping", fallback)
        self.assertTrue(fallback.endswith("assistant: "))

        chunk = ts.format_sse_chunk("chatcmpl-1", "demo-model", 100, content="你好")
        self.assertTrue(chunk.startswith("data: "))
        self.assertTrue(chunk.endswith("\n\n"))
        obj = json.loads(chunk[len("data: ") :].strip())
        self.assertEqual(obj["object"], "chat.completion.chunk")
        self.assertEqual(obj["model"], "demo-model")
        self.assertEqual(obj["choices"][0]["delta"]["content"], "你好")
        self.assertEqual(ts.SSE_DONE, "data: [DONE]\n\n")

        models = ts.format_models_response("demo-model", created=100)
        self.assertEqual(models["object"], "list")
        self.assertEqual(models["data"][0]["id"], "demo-model")

        resp = ts.format_completion_response("chatcmpl-1", "demo-model", 100, "pong", 5, 2)
        self.assertEqual(resp["object"], "chat.completion")
        self.assertEqual(resp["choices"][0]["message"]["content"], "pong")
        self.assertEqual(resp["usage"]["total_tokens"], 7)

        trimmed, hit = ts.apply_stop_strings("hello world<END>tail", ["<END>"])
        self.assertEqual(trimmed, "hello world")
        self.assertTrue(hit)

    def test_validate_chat_messages_and_stopping_criteria(self):
        import threading
        import torch_server_helper as ts

        self.assertIsNotNone(ts.validate_chat_messages(None))
        self.assertIsNotNone(ts.validate_chat_messages([]))
        self.assertIsNotNone(ts.validate_chat_messages(["not-a-dict"]))
        self.assertIsNotNone(ts.validate_chat_messages([{"role": "user", "content": "ok"}, 123]))
        self.assertIsNone(ts.validate_chat_messages([{"role": "user", "content": "hi"}]))

        ev = threading.Event()
        criteria = ts.CancelEventStoppingCriteria(ev)
        self.assertFalse(criteria(None, None))
        ev.set()
        self.assertTrue(criteria(None, None))

        class _BaseCriteria:
            pass

        hf_list = ts.build_hf_stopping_criteria(ev, _BaseCriteria, list)
        self.assertEqual(len(hf_list), 1)
        self.assertIsInstance(hf_list[0], _BaseCriteria)
        self.assertTrue(hf_list[0](None, None))
        ev.clear()
        self.assertFalse(hf_list[0](None, None))

    def test_dml_fp16_fallback_sync_and_stream(self):
        import contextlib
        import threading
        import torch_server_helper as ts

        self.assertTrue(ts.is_dml_dtype_error(RuntimeError("Half precision not implemented for DML")))
        self.assertFalse(ts.is_dml_dtype_error(RuntimeError("out of memory")))

        class _FakeTorch:
            float16 = "fp16"
            float32 = "fp32"

            @staticmethod
            def inference_mode():
                return contextlib.nullcontext()

        class _FakeTensor:
            def __init__(self, vals):
                self._vals = vals
                self.shape = (len(vals),)

            def __getitem__(self, item):
                return _FakeTensor(self._vals[item])

        class _FakeModel:
            def __init__(self, mode):
                self.mode = mode
                self.calls = 0
                self.cast_to = None

            def to(self, dtype=None):
                self.cast_to = dtype
                return self

            def generate(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("float16 unsupported operator on DirectML")
                streamer = kwargs.get("streamer")
                if streamer is not None:
                    streamer.push("ok")
                    streamer.end()
                    return None
                return [_FakeTensor([10, 20, 30])]

        class _FakeStreamer:
            def __init__(self, _tok, skip_prompt=True, skip_special_tokens=True):
                del skip_prompt, skip_special_tokens
                self._items = []
                self._done = False
                self._cv = threading.Condition()

            def push(self, val):
                with self._cv:
                    self._items.append(val)
                    self._cv.notify_all()

            def end(self):
                with self._cv:
                    self._done = True
                    self._cv.notify_all()

            def __iter__(self):
                return self

            def __next__(self):
                with self._cv:
                    while not self._items and not self._done:
                        self._cv.wait()
                    if self._items:
                        return self._items.pop(0)
                    raise StopIteration

        class _FakeTok:
            pad_token_id = 0

            @staticmethod
            def decode(_ids, skip_special_tokens=True):
                del skip_special_tokens
                return "recovered"

        class _BaseCriteria:
            pass

        def _make_state():
            st = types.SimpleNamespace()
            st.torch = _FakeTorch()
            st.provider = "directml"
            st.dtype = "fp16"
            st.model_id = "demo"
            st.created = 1
            st.lock = threading.Lock()
            st.model = _FakeModel("both")
            st.tokenizer = _FakeTok()
            st.TextIteratorStreamer = _FakeStreamer
            st.StoppingCriteria = _BaseCriteria
            st.StoppingCriteriaList = list
            st.prepare_inputs = lambda _msgs: ({"input_ids": _FakeTensor([1, 2])}, 2)
            st.build_gen_kwargs = lambda _req, extra=None: dict(extra or {})
            return st

        def _invoke(handler_cls, state, req_body):
            raw_resp = io.BytesIO()
            inst = handler_cls.__new__(handler_cls)
            inst.wfile = raw_resp
            inst._status = None
            inst._headers = {}
            inst.send_response = lambda code: setattr(inst, "_status", code)
            inst.send_header = lambda k, v: inst._headers.__setitem__(k, v)
            inst.end_headers = lambda: None
            if req_body.get("stream"):
                inst._handle_stream(req_body, req_body["messages"], [], "c1", "demo", 1)
            else:
                inst._handle_sync(req_body, req_body["messages"], [], "c1", "demo", 1)
            return inst._status, inst._headers, raw_resp.getvalue().decode("utf-8")

        sync_state = _make_state()
        sync_handler = ts._make_handler(sync_state)
        status, _hdrs, body = _invoke(sync_handler, sync_state, {"messages": [{"role": "user", "content": "hi"}], "stream": False})
        self.assertEqual(status, 200)
        self.assertEqual(sync_state.dtype, "fp32")
        self.assertEqual(sync_state.model.cast_to, "fp32")
        self.assertEqual(sync_state.model.calls, 2)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "recovered")

        stream_state = _make_state()
        stream_handler = ts._make_handler(stream_state)
        status, _hdrs, body = _invoke(stream_handler, stream_state, {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        self.assertEqual(status, 200)
        self.assertEqual(stream_state.dtype, "fp32")
        self.assertEqual(stream_state.model.cast_to, "fp32")
        self.assertEqual(stream_state.model.calls, 2)
        self.assertIn('"content": "ok"', body)
        self.assertTrue(body.endswith(ts.SSE_DONE))

        # 若 DirectML FP32 转换本身抛 OOM，必须返回 HTTP 500 JSON，而非静默空响应。
        oom_state = _make_state()

        def _oom_to(dtype=None):
            del dtype
            raise RuntimeError("DirectML out of memory during float32 cast")

        oom_state.model.to = _oom_to
        oom_handler = ts._make_handler(oom_state)
        status, _hdrs, body = _invoke(oom_handler, oom_state, {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        self.assertEqual(status, 500)
        self.assertIn("out of memory", json.loads(body)["error"]["message"])

        # 输入准备阶段触发 FP32 转换 OOM 同样必须返回 HTTP 500 JSON。
        prep_oom_state = _make_state()
        prep_oom_state.model.to = _oom_to
        prep_oom_state.prepare_inputs = lambda _msgs: (_ for _ in ()).throw(RuntimeError("float16 unsupported operator"))
        prep_oom_handler = ts._make_handler(prep_oom_state)
        status, _hdrs, body = _invoke(prep_oom_handler, prep_oom_state, {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        self.assertEqual(status, 500)
        self.assertIn("out of memory", json.loads(body)["error"]["message"])

        # 发送 SSE 响应头时若出现非断连异常（headers_sent 仍为 False），同样返回 HTTP 500 JSON。
        hdr_err_state = _make_state()
        hdr_err_state.model.generate = lambda **kwargs: (kwargs["streamer"].push("hi"), kwargs["streamer"].end())
        hdr_err_handler = ts._make_handler(hdr_err_state)
        raw_resp = io.BytesIO()
        inst = hdr_err_handler.__new__(hdr_err_handler)
        inst.wfile = raw_resp
        inst._status = None
        inst._headers = {}

        def _fail_first_200(code):
            if code == 200:
                raise RuntimeError("header write boom")
            inst._status = code

        inst.send_response = _fail_first_200
        inst.send_header = lambda k, v: inst._headers.__setitem__(k, v)
        inst.end_headers = lambda: None
        inst._handle_stream({"messages": [{"role": "user", "content": "hi"}], "stream": True}, [{"role": "user", "content": "hi"}], [], "c1", "demo", 1)
        self.assertEqual(inst._status, 500)
        self.assertIn("header write boom", json.loads(raw_resp.getvalue().decode("utf-8"))["error"]["message"])


if __name__ == "__main__":
    unittest.main()
