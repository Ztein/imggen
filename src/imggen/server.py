"""HTTP-API för imggen — så andra projekt kan generera bilder utan egen nyckel.

Endast standardbiblioteket. Tänkt att köras bakom tailnet/localhost — servern
har ingen egen auth; åtkomstskyddet är att den bara binder lokalt och nås via
Tailscale.

    imggen-server --host 127.0.0.1 --port 8811

API:

    GET  /healthz
        → {"ok": true, "service": "imggen", "version": ...}

    POST /generate   (Content-Type: application/json)
        {
          "prompt": "...",                  # krävs
          "style": "...",                   # valfri gemensam stilrad
          "size": "1024x1536",
          "quality": "low|medium|high|auto",
          "background": "opaque|transparent",
          "output_format": "png|jpeg|webp",
          "input_fidelity": "low|high",     # bara med refs
          "refs": [                          # valfria referensbilder
            {"b64": "<base64>", "name": "rum.jpg"},
            "<base64>"                       # eller bara strängen (antas png)
          ],
          "response": "image|json"           # default "image" = råa bildbytes
        }
        → bildbytes (image/png|jpeg|webp), eller med "response":"json":
          {"b64": "...", "output_format": "png"}

Fel returneras som JSON: {"error": "..."} med status 400/502.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__
from ._core import DEFAULT_MODEL, DEFAULT_SIZE, ImageGenError, generate, resolve_api_key

MAX_BODY = 100 * 1024 * 1024  # 100 MB räcker gott för prompt + referensbilder
_CONTENT_TYPES = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}


def _decode_refs(refs: list, tmpdir: Path) -> list[Path]:
    """Skriv base64-referenser till temp-filer och returnera sökvägarna."""
    paths = []
    for i, ref in enumerate(refs):
        if isinstance(ref, str):
            b64, name = ref, f"ref{i}.png"
        elif isinstance(ref, dict) and "b64" in ref:
            b64, name = ref["b64"], ref.get("name") or f"ref{i}.png"
        else:
            raise ValueError(f"refs[{i}]: ange base64-sträng eller {{'b64': ..., 'name': ...}}")
        try:
            data = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError(f"refs[{i}]: ogiltig base64") from None
        # Bara filnamnet — ingen katalogtraversering via 'name'.
        path = tmpdir / f"{i}-{Path(name).name}"
        path.write_bytes(data)
        paths.append(path)
    return paths


class _Handler(BaseHTTPRequestHandler):
    server_version = f"imggen/{__version__}"

    def _send_json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 — BaseHTTPRequestHandler-konvention
        if self.path in ("/healthz", "/health"):
            self._send_json(200, {"ok": True, "service": "imggen", "version": __version__,
                                  "model": DEFAULT_MODEL})
        else:
            self._send_json(404, {"error": "okänd väg — använd GET /healthz eller POST /generate"})

    def do_POST(self):  # noqa: N802
        if self.path != "/generate":
            self._send_json(404, {"error": "okänd väg — använd POST /generate"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY:
                self._send_json(400, {"error": f"Content-Length krävs, max {MAX_BODY} byte"})
                return
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = req.get("prompt")
            if not prompt or not isinstance(prompt, str):
                self._send_json(400, {"error": "'prompt' (sträng) krävs"})
                return
            output_format = req.get("output_format") or "png"

            with tempfile.TemporaryDirectory(prefix="imggen-refs-") as tmp:
                refs = _decode_refs(req.get("refs") or [], Path(tmp)) or None
                image = generate(
                    prompt,
                    refs=refs,
                    style=req.get("style"),
                    size=req.get("size") or DEFAULT_SIZE,
                    quality=req.get("quality") or "high",
                    background=req.get("background") or "opaque",
                    output_format=output_format,
                    input_fidelity=req.get("input_fidelity"),
                    model=req.get("model") or DEFAULT_MODEL,
                )
        except json.JSONDecodeError:
            self._send_json(400, {"error": "kroppen är inte giltig JSON"})
            return
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except ImageGenError as exc:
            self._send_json(502, {"error": str(exc)})
            return

        if req.get("response") == "json":
            self._send_json(200, {"b64": base64.b64encode(image).decode("ascii"),
                                  "output_format": output_format})
        else:
            self.send_response(200)
            self.send_header("Content-Type", _CONTENT_TYPES.get(output_format, "application/octet-stream"))
            self.send_header("Content-Length", str(len(image)))
            self.end_headers()
            self.wfile.write(image)

    def log_message(self, fmt, *args):  # kompakt stdout-logg (hamnar i launchd-loggen)
        print(f"{self.address_string()} {fmt % args}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="imggen-server", description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="127.0.0.1", help="Bind-adress (default 127.0.0.1).")
    p.add_argument("--port", type=int, default=8811, help="Port (default 8811).")
    args = p.parse_args(argv)

    resolve_api_key()  # faila direkt vid start om nyckel saknas, inte vid första anropet
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    print(f"imggen-server {__version__} lyssnar på http://{args.host}:{args.port} "
          f"(modell {DEFAULT_MODEL})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
