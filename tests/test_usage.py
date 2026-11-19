"""Tester för tokenförbrukning (usage) per bild, mot lokala mockar av OpenAI,
Replicate och fal. Kör: PYTHONPATH=src python -m unittest -v"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from imggen import _core, _fal, _replicate, server
from imggen._core import GenerateResult, generate, generate_batch, generate_result

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32

# Formen OpenAI faktiskt svarar med (hämtad från gpt-image-2.6-flare 2026-11-19).
GEN_USAGE = {
    "input_tokens": 11,
    "input_tokens_details": {"image_tokens": 0, "text_tokens": 11},
    "output_tokens": 824,
    "output_tokens_details": {"image_tokens": 824, "text_tokens": 0},
    "total_tokens": 835,
}
EDIT_USAGE = {
    "input_tokens": 1043,
    "input_tokens_details": {"image_tokens": 1024, "text_tokens": 19},
    "output_tokens": 824,
    "output_tokens_details": {"image_tokens": 824, "text_tokens": 0},
    "total_tokens": 1867,
}


class _OpenAIMock(BaseHTTPRequestHandler):
    with_usage = True

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        resp = {"created": 1, "data": [{"b64_json": base64.b64encode(PNG).decode()}]}
        if type(self).with_usage:
            resp["usage"] = EDIT_USAGE if self.path.endswith("/edits") else GEN_USAGE
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class UsageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock = ThreadingHTTPServer(("127.0.0.1", 0), _OpenAIMock)
        threading.Thread(target=cls.mock.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{cls.mock.server_port}/v1/images"
        cls.old = (_core.ENDPOINT, _core.EDIT_ENDPOINT)
        _core.ENDPOINT, _core.EDIT_ENDPOINT = base + "/generations", base + "/edits"
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ref = Path(cls.tmp.name) / "rum.png"
        cls.ref.write_bytes(PNG)

    @classmethod
    def tearDownClass(cls):
        _core.ENDPOINT, _core.EDIT_ENDPOINT = cls.old
        cls.mock.shutdown()
        cls.tmp.cleanup()

    def setUp(self):
        _OpenAIMock.with_usage = True

    # --- biblioteket ----------------------------------------------------------
    def test_generate_result_passes_openai_usage_through(self):
        res = generate_result("a fox", model="gpt-image-2.6-flare", api_key="sk-test")
        self.assertIsInstance(res, GenerateResult)
        self.assertEqual(res.image, PNG)
        self.assertIsNone(res.path)
        self.assertEqual(res.usage["provider"], "openai")
        self.assertEqual(res.usage["model"], "gpt-image-2.6-flare")
        self.assertEqual(res.usage["unit"], "tokens")
        for key, val in GEN_USAGE.items():
            self.assertEqual(res.usage[key], val)

    def test_edit_usage_counts_reference_image_tokens(self):
        res = generate_result("blue", refs=[self.ref], api_key="sk-test")
        self.assertEqual(res.usage["model"], _core.DEFAULT_MODEL)
        self.assertEqual(res.usage["input_tokens_details"]["image_tokens"], 1024)

    def test_missing_usage_is_none_not_zero(self):
        _OpenAIMock.with_usage = False
        res = generate_result("a fox", api_key="sk-test")
        self.assertIsNone(res.usage)

    def test_generate_keeps_its_return_types(self):
        self.assertEqual(generate("a fox", api_key="sk-test"), PNG)
        out = Path(self.tmp.name) / "fox.png"
        self.assertEqual(generate("a fox", api_key="sk-test", out_path=out), out)
        res = generate_result("a fox", api_key="sk-test", out_path=out)
        self.assertEqual(res.path, out)
        self.assertEqual(res.image, PNG)

    def test_batch_results_carry_usage(self):
        out = Path(self.tmp.name) / "batch"
        results = generate_batch([{"id": "a", "prompt": "x"}, {"id": "b", "prompt": "y"}],
                                 out_dir=out, api_key="sk-test", force=True)
        self.assertTrue(all(r.ok for r in results))
        self.assertEqual([r.usage["output_tokens"] for r in results], [824, 824])

    # --- leverantörer utan tokens ----------------------------------------------
    def test_fal_reports_null_usage(self):
        orig = _fal.generate_fal
        _fal.generate_fal = lambda *a, **k: PNG
        try:
            res = generate_result("a fox", model="flux-3-klein", api_key="k")
        finally:
            _fal.generate_fal = orig
        self.assertEqual(res.image, PNG)
        self.assertIsNone(res.usage)

    def test_replicate_usage_from_metrics(self):
        pred = {"status": "succeeded", "metrics": {"predict_time": 3.25}}
        self.assertEqual(_replicate.usage_from_prediction("qwen-image-2.1", pred),
                         {"provider": "replicate", "model": "qwen-image-2.1",
                          "unit": "seconds", "predict_time": 3.25})
        self.assertIsNone(_replicate.usage_from_prediction("qwen-image-2.1", {"status": "succeeded"}))

    # --- HTTP-servern ---------------------------------------------------------
    def test_server_returns_usage_in_json_and_header(self):
        os.environ["OPENAI_API_KEY"] = "sk-test"
        srv = ThreadingHTTPServer(("127.0.0.1", 0), server._Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_port}"

        def post(obj):
            req = urllib.request.Request(base + "/generate", data=json.dumps(obj).encode(),
                                         headers={"Content-Type": "application/json"})
            return urllib.request.urlopen(req)

        try:
            body = json.loads(post({"prompt": "a fox", "response": "json"}).read())
            self.assertEqual(base64.b64decode(body["b64"]), PNG)
            self.assertEqual(body["usage"]["output_tokens"], 824)
            self.assertEqual(body["usage"]["model"], _core.DEFAULT_MODEL)

            raw = post({"prompt": "a fox", "model": "gpt-image-2.6-flare"})
            self.assertEqual(raw.read(), PNG)
            header = json.loads(raw.headers["X-Imggen-Usage"])
            self.assertEqual(header["total_tokens"], 835)
            self.assertEqual(header["model"], "gpt-image-2.6-flare")

            _OpenAIMock.with_usage = False
            raw = post({"prompt": "a fox"})
            self.assertEqual(raw.headers["X-Imggen-Usage"], "null")
            body = json.loads(post({"prompt": "a fox", "response": "json"}).read())
            self.assertIn("usage", body)
            self.assertIsNone(body["usage"])
        finally:
            srv.shutdown()
            del os.environ["OPENAI_API_KEY"]


if __name__ == "__main__":
    unittest.main()
