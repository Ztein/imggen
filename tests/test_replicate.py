"""Tester för Replicate-backenden mot en lokal mock av api.replicate.com.

Kör: PYTHONPATH=src python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from imggen import _replicate
from imggen._core import ImageGenError, generate

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
VERSION = "a" * 64


class _ReplicateMock(BaseHTTPRequestHandler):
    calls: list = []
    mode = "ok"  # ok | slow | failed | 402
    polls = 0

    def _send(self, status: int, obj=None, raw: bytes | None = None):
        data = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _base(self):
        return f"http://127.0.0.1:{self.server.server_port}"

    def do_GET(self):  # noqa: N802
        cls = type(self)
        cls.calls.append({"method": "GET", "path": self.path, "auth": self.headers["Authorization"]})
        if self.path.startswith("/models/"):
            self._send(200, {"latest_version": {"id": VERSION}})
        elif self.path.startswith("/predictions/"):
            cls.polls += 1
            self._send(200, {"id": "p1", "status": "succeeded",
                             "output": [self._base() + "/deliver/out.png"]})
        elif self.path.startswith("/deliver/"):
            self._send(200, raw=PNG)
        else:
            self._send(404, {"detail": "nope"})

    def do_POST(self):  # noqa: N802
        cls = type(self)
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        call = {"method": "POST", "path": self.path, "auth": self.headers["Authorization"],
                "prefer": self.headers.get("Prefer"), "ctype": self.headers["Content-Type"]}
        if self.path == "/files":
            call["size"] = len(raw)
            cls.calls.append(call)
            self._send(201, {"urls": {"get": self._base() + "/files/f1"}})
            return
        call["body"] = json.loads(raw)
        cls.calls.append(call)
        if self.mode == "402":
            self._send(402, {"detail": "You have insufficient credit"})
        elif self.mode == "failed":
            self._send(201, {"id": "p1", "status": "failed", "error": "CUDA out of memory"})
        elif self.mode == "slow":
            self._send(201, {"id": "p1", "status": "starting",
                             "urls": {"get": self._base() + "/predictions/p1"}})
        else:
            out = self._base() + "/deliver/out.png"
            model_out = out if "klein" in json.dumps(call["body"]) else [out]
            self._send(201, {"id": "p1", "status": "succeeded", "output": model_out})

    def log_message(self, *a):
        pass


class ReplicateBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock = ThreadingHTTPServer(("127.0.0.1", 0), _ReplicateMock)
        threading.Thread(target=cls.mock.serve_forever, daemon=True).start()
        _replicate.API = f"http://127.0.0.1:{cls.mock.server_port}"
        _replicate.POLL_SECONDS = 0
        cls.tmp = tempfile.TemporaryDirectory()
        cls.small = Path(cls.tmp.name) / "rum.png"
        cls.small.write_bytes(PNG)
        cls.big = Path(cls.tmp.name) / "stor.jpg"
        cls.big.write_bytes(b"\xff\xd8" + b"\x00" * 4096)

    @classmethod
    def tearDownClass(cls):
        cls.mock.shutdown()
        cls.tmp.cleanup()

    def setUp(self):
        _ReplicateMock.calls, _ReplicateMock.mode, _ReplicateMock.polls = [], "ok", 0
        _replicate._versions.clear()
        _replicate.DATA_URI_LIMIT = 1024 * 1024

    def preds(self):
        return [c for c in _ReplicateMock.calls if c["path"] == "/predictions"]

    # --- ren input-byggning ---------------------------------------------------
    def test_qwen_input_rounds_size_and_splits_refs(self):
        inp = _replicate.build_input("qwen-image-2.1", "p", ["u1", "u2", "u3"], "1000x1500", "png")
        self.assertEqual((inp["width"], inp["height"]), (992, 1504))
        self.assertEqual(inp["image"], "u1")
        self.assertEqual(inp["reference_images"], ["u2", "u3"])

    def test_klein_rejects_refs_and_jpeg(self):
        with self.assertRaisesRegex(ValueError, "referensbilder"):
            _replicate.build_input("flux-3-klein-replicate", "p", ["u"], "1024x1024", "png")
        with self.assertRaises(ValueError):
            _replicate.build_input("qwen-image-2.1", "p", [], "1024x1024", "jpeg")
        with self.assertRaises(ValueError):
            _replicate.build_input("qwen-image-2.1", "p", ["u"] * 11, "1024x1024", "png")

    # --- hela generate() mot mocken -------------------------------------------
    def test_qwen_text_to_image_end_to_end(self):
        data = generate("a fox", model="qwen-image-2.1", api_key="r8_test", style="clay")
        self.assertEqual(data, PNG)
        pred = self.preds()[0]
        self.assertEqual(pred["auth"], "Bearer r8_test")
        self.assertEqual(pred["prefer"], "wait=60")
        self.assertEqual(pred["body"]["version"], VERSION)
        self.assertEqual(pred["body"]["input"]["prompt"], "clay\n\na fox")
        dl = [c for c in _ReplicateMock.calls if c["path"].startswith("/deliver/")][0]
        self.assertEqual(dl["auth"], "Bearer r8_test")  # Replicates filer kräver auth

    def test_version_is_cached(self):
        generate("a", model="qwen-image-2.1", api_key="t")
        generate("b", model="qwen-image-2.1", api_key="t")
        lookups = [c for c in _ReplicateMock.calls if c["path"].startswith("/models/")]
        self.assertEqual(len(lookups), 1)
        self.assertEqual(lookups[0]["path"], "/models/replicate/qwen-image-2.1-lora")

    def test_small_ref_is_data_uri_big_ref_is_uploaded(self):
        _replicate.DATA_URI_LIMIT = 1000
        generate("furnish", model="qwen-image-2.1", refs=[self.small, self.big], api_key="t")
        inp = self.preds()[0]["body"]["input"]
        self.assertTrue(inp["image"].startswith("data:image/png;base64,"))
        self.assertTrue(inp["reference_images"][0].endswith("/files/f1"))
        upload = [c for c in _ReplicateMock.calls if c["path"] == "/files"][0]
        self.assertTrue(upload["ctype"].startswith("multipart/form-data"))

    def test_klein_single_uri_output(self):
        self.assertEqual(generate("a fox", model="flux-3-klein-replicate", api_key="t"), PNG)
        self.assertEqual(self.preds()[0]["body"]["input"]["width"], 1024)

    def test_slow_prediction_is_polled(self):
        _ReplicateMock.mode = "slow"
        self.assertEqual(generate("x", model="qwen-image-2.1", api_key="t"), PNG)
        self.assertEqual(_ReplicateMock.polls, 1)

    def test_failed_prediction_is_an_error(self):
        _ReplicateMock.mode = "failed"
        with self.assertRaisesRegex(ImageGenError, "CUDA out of memory"):
            generate("x", model="qwen-image-2.1", api_key="t")

    def test_no_credit_is_402_without_retry(self):
        _ReplicateMock.mode = "402"
        with self.assertRaises(ImageGenError) as cm:
            generate("x", model="qwen-image-2.1", api_key="t")
        self.assertEqual(cm.exception.status, 402)
        self.assertEqual(len(self.preds()), 1)

    def test_refs_rejected_before_any_upload(self):
        with self.assertRaises(ValueError):
            generate("x", model="flux-3-klein-replicate", refs=[self.small], api_key="t")
        self.assertEqual(_ReplicateMock.calls, [])


if __name__ == "__main__":
    unittest.main()
