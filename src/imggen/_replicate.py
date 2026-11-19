"""Öppna bildmodeller via Replicate (Qwen-Image-2.1, FLUX 3 Image Klein).

Samma anropsform som övriga backends: prompt + valfria referensbilder in,
bildbytes ut. Bara standardbiblioteket.

Flöde: slå upp modellens senaste version (GET /v1/models/{owner}/{name}),
skapa en prediction med ``Prefer: wait`` (upp till 60 s synkront), polla
``urls.get`` om den inte hann klart, och ladda ner resultatfilen.
Referensbilder under 1 MB skickas som data-URI, större laddas upp via
Files-API:t. Nyckel: ``REPLICATE_API_TOKEN``.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

API = os.environ.get("IMGGEN_REPLICATE_BASE", "https://api.replicate.com/v1")
DATA_URI_LIMIT = 1024 * 1024  # Replicate rekommenderar data-URI bara under 1 MB
POLL_SECONDS = 2

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
_RETRY = {429, 500, 502, 503, 504}

# modellnamn i imggen → Replicate-modell och egenskaper
REPLICATE_MODELS: dict[str, dict] = {
    "qwen-image-2.1": {
        "slug": "replicate/qwen-image-2.1-lora",  # tom lora = basmodellen
        "max_refs": 10,
        "multiple": 32,                            # width/height i multiplar av 32
        "formats": {"png", "webp"},
    },
    "flux-3-klein-replicate": {
        "slug": "replicate/flux-3-klein-image-lora",
        "max_refs": 0,                             # bara text-till-bild på Replicate
        "multiple": 16,
        "formats": {"png"},
    },
}

_versions: dict[str, str] = {}
_versions_lock = threading.Lock()


def _round(v: int, multiple: int) -> int:
    return max(multiple, int(round(v / multiple)) * multiple)


def build_input(model: str, prompt: str, ref_urls: list[str], size: str, output_format: str) -> dict:
    """Bygg ``input`` för en prediction. Ren funktion — lätt att testa."""
    spec = REPLICATE_MODELS[model]
    if len(ref_urls) > spec["max_refs"]:
        if spec["max_refs"] == 0:
            raise ValueError(f"{model} stöder inte referensbilder på Replicate — använd qwen-image-2.1")
        raise ValueError(f"{model} tar högst {spec['max_refs']} referensbilder (fick {len(ref_urls)})")
    if output_format not in spec["formats"]:
        raise ValueError(
            f"{model} levererar bara {', '.join(sorted(spec['formats']))} — sätt output_format därefter"
        )
    try:
        w, h = (int(x) for x in size.lower().split("x"))
    except ValueError:
        raise ValueError(f"size måste vara BREDDxHÖJD, t.ex. 1024x1536 (fick {size!r})") from None
    w, h = _round(w, spec["multiple"]), _round(h, spec["multiple"])
    if model == "flux-3-klein-replicate":
        if w * h > 4096 * 1024:
            raise ValueError(f"{model}: högst 4 megapixel (fick {w}x{h})")
        # Upsamplern är BFL:s rekommendation och samma som fal kör som default.
        return {"prompt": prompt, "width": w, "height": h}
    inp: dict = {"prompt": prompt, "width": w, "height": h, "num_outputs": 1,
                 "output_format": output_format}
    if ref_urls:
        inp["image"] = ref_urls[0]
        if len(ref_urls) > 1:
            inp["reference_images"] = ref_urls[1:]
    return inp


class _Client:
    def __init__(self, token: str, timeout: int, error_cls: type[Exception]):
        self.token, self.timeout, self.err = token, timeout, error_cls

    def call(self, method: str, url: str, body: Optional[bytes] = None,
             content_type: str = "application/json", extra: Optional[dict] = None,
             retries: int = 2) -> dict:
        last = None
        for attempt in range(retries + 1):
            headers = {"Authorization": f"Bearer {self.token}", **(extra or {})}
            if body is not None:
                headers["Content-Type"] = content_type
            req = urllib.request.Request(url, data=body, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                text = exc.read().decode("utf-8", errors="replace")
                msg = f"Replicate {exc.code}: {text[:400]}"
                if exc.code == 402:
                    msg += (" — Replicate-kontot saknar krediter; fyll på under "
                            "replicate.com/account/billing (skicka inte om förrän dess)")
                last = self.err(msg, exc.code)
                if exc.code not in _RETRY:
                    break
            except urllib.error.URLError as exc:
                last = self.err(f"Nätverksfel mot Replicate: {exc.reason}")
            if attempt < retries:
                time.sleep(5 * (attempt + 1))
        raise last

    def download(self, url: str) -> bytes:
        if url.startswith("data:"):
            return base64.b64decode(url.partition(",")[2])
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.token}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, OSError) as exc:
            raise self.err(f"Kunde inte hämta bilden från Replicate: {exc}") from None

    def version(self, slug: str) -> str:
        with _versions_lock:
            if slug in _versions:
                return _versions[slug]
        info = self.call("GET", f"{API}/models/{slug}")
        vid = (info.get("latest_version") or {}).get("id")
        if not vid:
            raise self.err(f"Replicate-modellen {slug} har ingen publicerad version")
        with _versions_lock:
            _versions[slug] = vid
        return vid

    def upload(self, path: Path) -> str:
        """Liten fil → data-URI; större → Files-API, returnerar dess url."""
        mime = _MIME.get(path.suffix.lower(), "image/png")
        data = path.read_bytes()
        if len(data) <= DATA_URI_LIMIT:
            return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        boundary = "imggen" + os.urandom(12).hex()
        body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="content"; '
            f'filename="{path.name}"\r\nContent-Type: {mime}\r\n\r\n'
        ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
        resp = self.call("POST", f"{API}/files", body, f"multipart/form-data; boundary={boundary}")
        try:
            return resp["urls"]["get"]
        except (KeyError, TypeError):
            raise self.err(f"Oväntat svar från Replicates Files-API: {json.dumps(resp)[:300]}") from None


def generate_replicate(
    model: str,
    prompt: str,
    *,
    ref_paths: list[Path],
    size: str,
    output_format: str,
    api_key: str,
    timeout: int,
    error_cls: type[Exception],
) -> tuple[bytes, Optional[dict]]:
    """Returnerar (bild-bytes, förbrukning) — se ``usage_from_prediction``."""
    spec = REPLICATE_MODELS[model]
    # Validera mot modellens gränser innan något laddas upp.
    build_input(model, prompt, ["x"] * len(ref_paths), size, output_format)
    client = _Client(api_key, timeout, error_cls)
    inp = build_input(model, prompt, [client.upload(p) for p in ref_paths], size, output_format)
    body = json.dumps({"version": client.version(spec["slug"]), "input": inp}).encode("utf-8")
    pred = client.call("POST", f"{API}/predictions", body, extra={"Prefer": "wait=60"})

    deadline = time.monotonic() + timeout
    while pred.get("status") in ("starting", "processing"):
        if time.monotonic() > deadline:
            raise error_cls(f"{model}: Replicate blev inte klar inom {timeout}s (id {pred.get('id')})")
        time.sleep(POLL_SECONDS)
        pred = client.call("GET", pred["urls"]["get"])

    if pred.get("status") != "succeeded":
        raise error_cls(f"{model}: Replicate-körningen {pred.get('status')}: {pred.get('error')}")
    out = pred.get("output")
    url = out[0] if isinstance(out, list) and out else out
    if not isinstance(url, str):
        raise error_cls(f"Oväntat output från Replicate: {json.dumps(out)[:300]}")
    return client.download(url), usage_from_prediction(model, pred)


def usage_from_prediction(model: str, pred: dict) -> Optional[dict]:
    """GPU-sekunder som Replicate rapporterar (``metrics.predict_time``), annars None.

    Replicate tar betalt per GPU-sekund; priset per sekund beror på hårdvaran, så
    klienten räknar kostnaden själv. Saknas måttet gissar vi inte.
    """
    t = (pred.get("metrics") or {}).get("predict_time")
    if not isinstance(t, (int, float)):
        return None
    return {"provider": "replicate", "model": model, "unit": "seconds", "predict_time": t}
