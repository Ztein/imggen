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
          "input_fidelity": "...",          # OBS: stöds EJ av OpenAI-modellerna → 400 från OpenAI
          "model": "gpt-image-2.6-sunburst",# default; "gpt-image-2.6-flare" = snabbare;
                                            # "gpt-image-2" stängs av 2027-02-10;
                                            # eller öppna modeller via fal.ai:
                                            # "flux-3-klein" (≤10 refs) / "fibo-2" (≤4 refs, bara png)
                                            # eller via Replicate: "qwen-image-2.1" (≤10 refs,
                                            # png/webp) / "flux-3-klein-replicate" (inga refs)
          "refs": [                          # valfria referensbilder
            {"b64": "<base64>", "name": "rum.jpg"},
            "<base64>"                       # eller bara strängen (antas png)
          ],
          "response": "image|json"           # default "image" = råa bildbytes
        }
        → bildbytes (image/png|jpeg|webp), eller med "response":"json":
          {"b64": "...", "output_format": "png", "usage": {...} | null}

Förbrukning (usage): vad bilden faktiskt drog, för att räkna faktisk kostnad.
Med råa bytes ligger samma JSON i svarsheadern X-Imggen-Usage ("null" om
leverantören inte rapporterar något; saknas headern är servern äldre än 0.6.0).
OpenAI-modellerna: {"provider": "openai", "model": "...", "unit": "tokens",
"input_tokens", "input_tokens_details": {"text_tokens", "image_tokens"},
"output_tokens", "output_tokens_details": {...}, "total_tokens"} — OpenAI:s egna
fält oförändrade; referensbilder syns som input image_tokens. Kostnad = tokens ×
tokenpris för modellen (gpt-image-2.6: text in $5, bild in $8, bild ut $30 per
1M tokens, 2026-11). Replicate: {"provider": "replicate", "unit": "seconds",
"predict_time"} (GPU-sekunder). fal: null. Imggen gissar aldrig en förbrukning.

De öppna modellerna kräver FAL_KEY (flux-3-klein, fibo-2) eller REPLICATE_API_TOKEN
(qwen-image-2.1, flux-3-klein-replicate) på servern. 402 = kontot saknar krediter. De stöder inte
"background":"transparent" och ignorerar quality/input_fidelity. Storlek: Klein tar
exakta mått 256–4096 px; Fibo väljer närmaste bildformat vid ≈1 megapixel.
GET /healthz visar vilka modeller som är tillgängliga (har nyckel).

Fel returneras som JSON: {"error": "...", "upstream_status": ..., "hint": ...}.
Status: 400 = fel i din request. 429 = OpenAI-begränsning — fältet "reason" säger
vilken: "quota" (pengar/kvot slut — skicka inte om, kontot behöver påfyllning)
eller "rate_limit" (sakta ner och försök igen). 502 = annat OpenAI-fel;
transienta 5xx har redan fått automatiska omförsök på servern.

OBS: OpenAI maskerar sitt innehållsfilter som "server_error" (500). Failar samma
prompt/referensbild deterministiskt medan andra går igenom är det troligen
filtret — formulera om prompten eller byt referensbild, felsök inte nätverket.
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
from ._core import (
    DEFAULT_MODEL,
    DEFAULT_SIZE,
    MODELS,
    ImageGenError,
    generate_result,
    key_env_for,
    resolve_api_key,
)


def _available_models() -> list[str]:
    """Modeller vars nyckel finns (env eller .env) — visas i /healthz."""
    out = []
    for m in MODELS:
        try:
            resolve_api_key(None, key_env_for(m))
            out.append(m)
        except ImageGenError:
            pass
    return out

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
                                  "model": DEFAULT_MODEL, "models": _available_models()})
        elif self.path == "/":
            # Självdokumentation: en agent som bara känner endpointen hittar API:t här.
            self._send_json(200, {"service": "imggen", "version": __version__,
                                  "model": DEFAULT_MODEL, "models": _available_models(),
                                  "usage": __doc__})
        else:
            self._send_json(404, {"error": "okänd väg — GET / (API-doc), GET /healthz eller POST /generate"})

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
                result = generate_result(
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
            # Släpp igenom uppströms status där den är en tydlig signal för klienten;
            # övriga uppströmsfel blir 502 (transienta 5xx har redan fått omförsök i _core).
            # fal svarar 422 på valideringsfel — för klienten är det en 400.
            status = 400 if exc.status == 422 else exc.status
            status = status if status in (400, 401, 402, 403, 429) else 502
            obj = {"error": str(exc)}
            if exc.status:
                obj["upstream_status"] = exc.status
            if exc.status == 429:
                # Gör skillnaden maskinläsbar: kvot/pengar slut vs vanlig rate limit.
                if "insufficient_quota" in str(exc):
                    obj["reason"] = "quota"
                    obj["hint"] = ("OpenAI-kontots kvot/pengar är slut — skicka INTE om; "
                                   "kontot på Minin behöver fyllas på.")
                else:
                    obj["reason"] = "rate_limit"
                    obj["hint"] = "OpenAI rate limit — sakta ner och försök igen om en stund."
            elif exc.status == 500:
                obj["hint"] = ("OpenAI 500 kan vara transient (omförsök är redan gjorda), men failar "
                               "samma prompt/referensbild deterministiskt medan andra går igenom är det "
                               "troligen OpenAI:s innehållsfilter — formulera om prompten eller byt "
                               "referensbild.")
            self._send_json(status, obj)
            return

        image = result.image
        if req.get("response") == "json":
            self._send_json(200, {"b64": base64.b64encode(image).decode("ascii"),
                                  "output_format": output_format, "usage": result.usage})
        else:
            self.send_response(200)
            self.send_header("Content-Type", _CONTENT_TYPES.get(output_format, "application/octet-stream"))
            self.send_header("Content-Length", str(len(image)))
            # Alltid med: "null" = leverantören rapporterade ingen förbrukning.
            # Saknas headern helt är servern äldre än v0.6.0.
            self.send_header("X-Imggen-Usage", json.dumps(result.usage, separators=(",", ":")))
            self.end_headers()
            self.wfile.write(image)

    def log_message(self, fmt, *args):  # kompakt stdout-logg (hamnar i launchd-loggen)
        print(f"{self.address_string()} {fmt % args}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="imggen-server", description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="127.0.0.1", help="Bind-adress (default 127.0.0.1).")
    p.add_argument("--port", type=int, default=8811, help="Port (default 8811).")
    args = p.parse_args(argv)

    resolve_api_key()  # faila direkt vid start om OpenAI-nyckel saknas, inte vid första anropet
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    print(f"imggen-server {__version__} lyssnar på http://{args.host}:{args.port} "
          f"(default {DEFAULT_MODEL}; tillgängliga: {', '.join(_available_models())})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
