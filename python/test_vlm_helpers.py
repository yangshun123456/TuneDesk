"""vlm_server_helper.py 与 torch_server_helper.py 多模态扩展的纯标准库单元测试。"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PYTHON_DIR = Path(__file__).resolve().parent
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

_ONE_PIXEL_PNG = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
).decode("ascii")
_VALID_DATA_URL = f"data:image/png;base64,{_ONE_PIXEL_PNG}"


class TestVLMMultimodalHelpers(unittest.TestCase):
    def test_is_vlm_model_dir_detection(self) -> None:
        import torch_server_helper as ts
        import vlm_server_helper as vs

        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                ("qwen2_5_vl", {"model_type": "qwen2_5_vl", "architectures": ["Qwen2_5_VLForConditionalGeneration"]}, True),
                ("llava", {"model_type": "llava", "architectures": ["LlavaForConditionalGeneration"]}, True),
                ("gemma3", {"model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"]}, True),
                ("qwen2_text", {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}, False),
            ]
            for name, cfg, want in cases:
                d = Path(tmp) / name
                d.mkdir()
                (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
                self.assertEqual(ts.is_vlm_model_dir(str(d)), want, f"torch helper failed for {name}")
                self.assertEqual(vs.is_vlm_model_dir(str(d)), want, f"vlm helper failed for {name}")

    def test_parse_multimodal_messages_valid_and_invalid(self) -> None:
        import torch_server_helper as ts

        msgs = [
            {"role": "system", "content": "你是识图助手"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "描述图片"},
                    {"type": "image_url", "image_url": {"url": _VALID_DATA_URL}},
                ],
            },
        ]
        norm, urls = ts.parse_multimodal_messages(msgs)
        self.assertEqual(len(urls), 1)
        self.assertEqual(urls[0], _VALID_DATA_URL)
        self.assertEqual(norm[0]["content"], "你是识图助手")
        self.assertIsInstance(norm[1]["content"], list)

        # 非法 base64 拒绝
        bad_msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!NOTBASE64!!!"}}]}]
        self.assertIsNotNone(ts.validate_chat_messages(bad_msgs))
        with self.assertRaises(ValueError):
            ts.parse_multimodal_messages(bad_msgs)

        # 非法 MIME 拒绝
        bad_mime = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/svg+xml;base64,PHN2Zz4="}}]}]
        with self.assertRaises(ValueError):
            ts.parse_multimodal_messages(bad_mime)

        # 超 10 MiB 拒绝
        oversized_b64 = base64.b64encode(b"x" * (10 * 1024 * 1024 + 1)).decode("ascii")
        big_url = f"data:image/png;base64,{oversized_b64}"
        big_msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": big_url}}]}]
        with self.assertRaisesRegex(ValueError, "10"):
            ts.parse_multimodal_messages(big_msgs)

    def test_materialize_temp_images_cleans_up_on_error(self) -> None:
        import vlm_server_helper as vs

        created_paths: list[str] = []
        orig_decode = vs.decode_image_data_url

        def _track_decode(data_url: str):
            raw, ext = orig_decode(data_url)
            return raw, ext

        bad_second = [_VALID_DATA_URL, "data:image/png;base64,%%%INVALID%%%"]
        with tempfile.TemporaryDirectory() as tmp:
            # 拦截 mkstemp 记录所有创建过的临时文件路径，确认异常时被彻底删除
            orig_mkstemp = tempfile.mkstemp

            def _tracked_mkstemp(*args, **kwargs):
                fd, path = orig_mkstemp(*args, **kwargs)
                created_paths.append(path)
                return fd, path

            with unittest.mock.patch.object(tempfile, "mkstemp", side_effect=_tracked_mkstemp):
                with self.assertRaises(ValueError):
                    vs.materialize_data_urls_to_tempfiles(bad_second, temp_dir=tmp)

        self.assertEqual(len(created_paths), 1)
        for p in created_paths:
            self.assertFalse(os.path.exists(p), f"temp file leaked: {p}")

    def test_vlm_http_handler_rejects_bad_image_with_400_json(self) -> None:
        import vlm_server_helper as vs

        fake_state = unittest.mock.MagicMock()
        fake_state.model_id = "qwen-vl"
        fake_state.created = 1
        handler_cls = vs._make_handler(fake_state)

        payload = json.dumps({
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,BAD!!!"}}]}
            ],
            "stream": False,
        }).encode("utf-8")

        raw_resp = io.BytesIO()
        inst = handler_cls.__new__(handler_cls)
        inst.path = "/v1/chat/completions"
        inst.headers = {"Content-Length": str(len(payload))}
        inst.rfile = io.BytesIO(payload)
        inst.wfile = raw_resp
        inst._status = None
        inst._headers = {}
        inst.send_response = lambda code: setattr(inst, "_status", code)
        inst.send_header = lambda k, v: inst._headers.__setitem__(k, v)
        inst.end_headers = lambda: None
        inst.do_POST()

        self.assertEqual(inst._status, 400)
        body = json.loads(raw_resp.getvalue().decode("utf-8"))
        self.assertIn("error", body)

    def test_vlm_stream_error_before_headers_returns_500_json(self) -> None:
        import vlm_server_helper as vs

        fake_state = unittest.mock.MagicMock()
        fake_state.model_id = "qwen-vl"
        fake_state.created = 1
        handler_cls = vs._make_handler(fake_state)

        payload = json.dumps({
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _VALID_DATA_URL}}]}
            ],
            "stream": True,
        }).encode("utf-8")

        raw_resp = io.BytesIO()
        inst = handler_cls.__new__(handler_cls)
        inst.path = "/v1/chat/completions"
        inst.headers = {"Content-Length": str(len(payload))}
        inst.rfile = io.BytesIO(payload)
        inst.wfile = raw_resp
        inst._status = None
        inst._headers = {}
        inst.send_response = lambda code: setattr(inst, "_status", code)
        inst.send_header = lambda k, v: inst._headers.__setitem__(k, v)
        inst.end_headers = lambda: None

        with mock.patch.object(vs, "materialize_data_urls_to_tempfiles", side_effect=OSError("disk full")):
            inst.do_POST()

        self.assertEqual(inst._status, 500)
        body = json.loads(raw_resp.getvalue().decode("utf-8"))
        self.assertIn("disk full", body["error"]["message"])

    def test_torch_plain_llm_rejects_image_and_processor_template(self) -> None:
        import torch_server_helper as ts

        fake_state = unittest.mock.MagicMock()
        fake_state.is_vlm = False
        fake_state.model_id = "qwen-text"
        fake_state.created = 1
        handler_cls = ts._make_handler(fake_state)

        payload = json.dumps({
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _VALID_DATA_URL}}]}
            ],
            "stream": False,
        }).encode("utf-8")

        raw_resp = io.BytesIO()
        inst = handler_cls.__new__(handler_cls)
        inst.path = "/v1/chat/completions"
        inst.headers = {"Content-Length": str(len(payload))}
        inst.rfile = io.BytesIO(payload)
        inst.wfile = raw_resp
        inst._status = None
        inst._headers = {}
        inst.send_response = lambda code: setattr(inst, "_status", code)
        inst.send_header = lambda k, v: inst._headers.__setitem__(k, v)
        inst.end_headers = lambda: None
        inst.do_POST()
        self.assertEqual(inst._status, 400)

        class _FakeNestedTok:
            chat_template = "tpl"

        class _FakeProcessor:
            chat_template = None
            tokenizer = _FakeNestedTok()

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
                return "RENDERED_OK"

        self.assertEqual(ts.build_chat_prompt(_FakeProcessor(), [{"role": "user", "content": "hi"}]), "RENDERED_OK")


if __name__ == "__main__":
    unittest.main()
