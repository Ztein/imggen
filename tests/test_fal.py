"""Tester för fal-backenden mot en lokal mock av fal.run. Kör: python -m unittest -v"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from imggen import _fal, compare, server
from imggen._core import ImageGenError, generate

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32


class _FalMock(BaseHTTPRequestHandler):
    calls: list = []
    mode = "ok"  # ok | nsfw | 422 | jpeg

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).calls.append({"path": self.path, "auth": self.headers["Authorization"], "body": body})
        if self.mode == "422":
            data = json.dumps({"detail": [{"msg": "bad"}]}).encode()
            self.send_response(422)
        else:
            img = JPEG if self.mode == "jpeg" else PNG
            uri = "data:image/png;base64," + base64.b64encode(img).decode()
            if self.path.startswith("/bria/"):
                resp = {"image": {"url": uri}, "images": [{"url": uri}], "vgl": {}}
            else:
                resp = {"images": [{"url": uri}], "has_nsfw_concepts": [self.mode == "nsfw"]}
            data = json.dumps(resp).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class FalBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock = ThreadingHTTPServer(("127.0.0.1", 0), _FalMock)
        threading.Thread(target=cls.mock.serve_forever, daemon=True).start()
        _fal.FAL_BASE = f"http://127.0.0.1:{cls.mock.server_port}"
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ref = Path(cls.tmp.name) / "rum.png"
        cls.ref.write_bytes(PNG)

    @classmethod
    def tearDownClass(cls):
        cls.mock.shutdown()
        cls.tmp.cleanup()

    def setUp(self):
        _FalMock.calls = []
        _FalMock.mode = "ok"

    # --- ren request-byggning -------------------------------------------------
    def test_klein_text_to_image_payload(self):
        ep, p = _fal.build_request("flux-3-klein", "a fox", [], "1024x1536", "png")
        self.assertEqual(ep, "blackforestlabs/flux-3/klein/text-to-image")
        self.assertEqual(p["image_size"], {"width": 1024, "height": 1536})
        self.assertEqual(p["prompt"], "a fox")
        self.assertTrue(p["sync_mode"])
        self.assertNotIn("image_urls", p)

    def test_klein_edit_sends_refs_as_data_uris(self):
        ep, p = _fal.build_request("flux-3-klein", "furnish", [self.ref, self.ref], "1280x960", "webp")
        self.assertEqual(ep, "blackforestlabs/flux-3/klein/edit-image")
        self.assertEqual(len(p["image_urls"]), 2)
        self.assertTrue(p["image_urls"][0].startswith("data:image/png;base64,"))
        self.assertEqual(p["output_format"], "webp")

    def test_fibo_edit_uses_instruction_and_aspect_ratio(self):
        ep, p = _fal.build_request("fibo-2", "furnish", [self.ref], "1024x1536", "png")
        self.assertEqual(ep, "bria/fibo-2/edit")
        self.assertEqual(p["instruction"], "furnish")
        self.assertEqual(p["aspect_ratio"], "2:3")
        self.assertNotIn("image_size", p)
        self.assertNotIn("output_format", p)

    def test_nearest_ratio(self):
        self.assertEqual(_fal.nearest_ratio(1280, 720), "16:9")
        self.assertEqual(_fal.nearest_ratio(1280, 960), "4:3")
        self.assertEqual(_fal.nearest_ratio(1024, 1024), "1:1")

    def test_limits_are_enforced(self):
        with self.assertRaises(ValueError):
            _fal.build_request("fibo-2", "x", [self.ref] * 5, "1024x1024", "png")
        with self.assertRaises(ValueError):
            _fal.build_request("fibo-2", "x", [], "1024x1024", "jpeg")
        with self.assertRaises(ValueError):
            _fal.build_request("flux-3-klein", "x", [], "5000x1024", "png")

    # --- hela generate() mot mocken -------------------------------------------
    def test_generate_klein_end_to_end(self):
        data = generate("a fox", model="flux-3-klein", api_key="test", style="clay")
        self.assertEqual(data, PNG)
        call = _FalMock.calls[0]
        self.assertEqual(call["path"], "/blackforestlabs/flux-3/klein/text-to-image")
        self.assertEqual(call["auth"], "Key test")
        self.assertEqual(call["body"]["prompt"], "clay\n\na fox")

    def test_generate_fibo_reads_image_field(self):
        out = Path(self.tmp.name) / "fibo.png"
        path = generate("furnish", model="fibo-2", refs=[self.ref], api_key="test", out_path=out)
        self.assertEqual(Path(path).read_bytes(), PNG)
        self.assertEqual(_FalMock.calls[0]["path"], "/bria/fibo-2/edit")

    def test_nsfw_flag_is_an_error(self):
        _FalMock.mode = "nsfw"
        with self.assertRaises(ImageGenError):
            generate("x", model="flux-3-klein", api_key="test")

    def test_validation_error_is_not_retried(self):
        _FalMock.mode = "422"
        with self.assertRaises(ImageGenError) as cm:
            generate("x", model="flux-3-klein", api_key="test")
        self.assertEqual(cm.exception.status, 422)
        self.assertEqual(len(_FalMock.calls), 1)

    def test_wrong_format_back_is_an_error(self):
        _FalMock.mode = "jpeg"
        with self.assertRaises(ImageGenError):
            generate("x", model="flux-3-klein", api_key="test", output_format="png")

    def test_transparent_and_unknown_model_rejected(self):
        with self.assertRaises(ValueError):
            generate("x", model="flux-3-klein", api_key="test", background="transparent")
        with self.assertRaises(ValueError):
            generate("x", model="nope", api_key="test")
        self.assertEqual(_FalMock.calls, [])

    def test_missing_fal_key_names_the_variable(self):
        env = os.environ.pop("FAL_KEY", None)
        cwd = os.getcwd()
        os.chdir(self.tmp.name)  # ingen .env här
        try:
            with self.assertRaisesRegex(ImageGenError, "FAL_KEY"):
                generate("x", model="fibo-2")
        finally:
            os.chdir(cwd)
            if env is not None:
                os.environ["FAL_KEY"] = env

    def test_openai_path_still_uses_bearer(self):
        from imggen import _core

        class OpenAIMock(BaseHTTPRequestHandler):
            seen = {}

            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers["Content-Length"]))
                type(self).seen = {"path": self.path, "auth": self.headers["Authorization"]}
                data = json.dumps({"data": [{"b64_json": base64.b64encode(PNG).decode()}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), OpenAIMock)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        old = _core.ENDPOINT
        _core.ENDPOINT = f"http://127.0.0.1:{srv.server_port}/v1/images/generations"
        try:
            self.assertEqual(generate("a fox", api_key="sk-test"), PNG)
            self.assertEqual(OpenAIMock.seen["auth"], "Bearer sk-test")
            self.assertEqual(_FalMock.calls, [])
        finally:
            _core.ENDPOINT = old
            srv.shutdown()

    # --- HTTP-servern ---------------------------------------------------------
    def test_server_routes_model_and_maps_422_to_400(self):
        os.environ["FAL_KEY"] = "test"
        srv = ThreadingHTTPServer(("127.0.0.1", 0), server._Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_port}"
        try:
            health = json.loads(urllib.request.urlopen(base + "/healthz").read())
            self.assertIn("flux-3-klein", health["models"])

            def post(obj):
                req = urllib.request.Request(base + "/generate", data=json.dumps(obj).encode(),
                                             headers={"Content-Type": "application/json"})
                return urllib.request.urlopen(req)

            ref_b64 = base64.b64encode(PNG).decode()
            resp = post({"prompt": "furnish", "model": "flux-3-klein", "refs": [ref_b64]})
            self.assertEqual(resp.read(), PNG)
            self.assertEqual(_FalMock.calls[-1]["path"], "/blackforestlabs/flux-3/klein/edit-image")

            _FalMock.mode = "422"
            with self.assertRaises(urllib.error.HTTPError) as cm:
                post({"prompt": "x", "model": "flux-3-klein"})
            self.assertEqual(cm.exception.code, 400)
            self.assertEqual(json.loads(cm.exception.read())["upstream_status"], 422)
        finally:
            srv.shutdown()
            del os.environ["FAL_KEY"]

    # --- jämförelsesidan ------------------------------------------------------
    def test_compare_page_hides_model_names(self):
        out = Path(self.tmp.name) / "cmp"
        models = ["gpt-image-2.6-sunburst", "flux-3-klein", "fibo-2"]
        for m in models:
            (out / m).mkdir(parents=True, exist_ok=True)
            (out / m / "fox.png").write_bytes(PNG)
        page = compare.build_page(out, models, [{"id": "fox", "prompt": "a fox"}], {}, {})
        text = page.read_text()
        for m in models:
            self.assertNotIn(m, text)
        blob = text.split('atob("')[1].split('")')[0]
        rows = json.loads(base64.b64decode(blob))
        self.assertEqual(sorted(c["model"] for c in rows[0]["cells"]), sorted(models))
        self.assertEqual([c["label"] for c in rows[0]["cells"]], ["A", "B", "C"])


if __name__ == "__main__":
    unittest.main()
