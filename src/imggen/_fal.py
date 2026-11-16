"""Öppna bildmodeller via fal.ai (FLUX 3 Image Klein, Fibo 2.0).

Samma anropsform som OpenAI-modellerna i ``_core.generate``: prompt + valfria
referensbilder in, bildbytes ut. Bara standardbiblioteket.

fal-anrop görs synkront mot ``https://fal.run/<endpoint>`` med
``Authorization: Key $FAL_KEY``. Referensbilder skickas som base64-data-URI:er
och ``sync_mode`` gör att bilden kommer tillbaka direkt i svaret (som data-URI),
så inget sparas i fal:s request-historik.
"""

from __future__ import annotations

import base64
import json
import math
import os
import urllib.request
from pathlib import Path
from typing import Callable, Optional

# Kan pekas om (t.ex. mot en lokal mock i testerna eller en egen GPU-worker
# med samma kontrakt).
FAL_BASE = os.environ.get("IMGGEN_FAL_BASE", "https://fal.run")

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}

# Fibo 2.0 tar bara bildformat (≈1 megapixel), inte exakta pixelmått.
_FIBO_RATIOS = [
    "1:1", "1:2", "1:3", "1:4", "1:5", "2:1", "2:3", "3:1", "3:2", "3:4", "4:1",
    "4:3", "4:5", "5:1", "5:4", "9:16", "9:21", "10:16", "16:9", "16:10", "21:9",
]

# modellnamn i imggen → fal-endpoints och egenskaper
FAL_MODELS: dict[str, dict] = {
    "flux-3-klein": {
        "t2i": "blackforestlabs/flux-3/klein/text-to-image",
        "edit": "blackforestlabs/flux-3/klein/edit-image",
        "max_refs": 10,
        "sizing": "pixels",       # image_size {width, height}, 256–4096
        "formats": {"png", "jpeg", "webp"},
    },
    "fibo-2": {
        "t2i": "bria/fibo-2/generate",
        "edit": "bria/fibo-2/edit",
        "max_refs": 4,
        "sizing": "aspect_ratio",  # närmaste bildformat i _FIBO_RATIOS
        "formats": {"png"},        # Bria levererar png; inget output_format-val
    },
}


def parse_size(size: str) -> tuple[int, int]:
    try:
        w, h = (int(x) for x in size.lower().split("x"))
    except ValueError:
        raise ValueError(f"size måste vara BREDDxHÖJD, t.ex. 1024x1536 (fick {size!r})") from None
    return w, h


def nearest_ratio(width: int, height: int) -> str:
    """Bria-formatet som ligger närmast W/H (jämfört i log-skala)."""
    target = math.log(width / height)

    def dist(r: str) -> float:
        a, b = (int(x) for x in r.split(":"))
        return abs(math.log(a / b) - target)

    return min(_FIBO_RATIOS, key=dist)


def _data_uri(path: Path) -> str:
    mime = _MIME.get(path.suffix.lower(), "image/png")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def sniff_format(data: bytes) -> Optional[str]:
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8"):
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def build_request(
    model: str,
    prompt: str,
    ref_paths: list[Path],
    size: str,
    output_format: str,
) -> tuple[str, dict]:
    """Returnera (endpoint, payload) för en fal-modell. Ren funktion — lätt att testa."""
    spec = FAL_MODELS[model]
    if len(ref_paths) > spec["max_refs"]:
        raise ValueError(f"{model} tar högst {spec['max_refs']} referensbilder (fick {len(ref_paths)})")
    if output_format not in spec["formats"]:
        raise ValueError(
            f"{model} levererar bara {', '.join(sorted(spec['formats']))} — sätt output_format därefter"
        )
    w, h = parse_size(size)
    payload: dict = {"sync_mode": True}

    if spec["sizing"] == "pixels":
        if not (256 <= w <= 4096 and 256 <= h <= 4096):
            raise ValueError(f"{model}: sidorna måste vara 256–4096 px (fick {size})")
        payload["image_size"] = {"width": w, "height": h}
        payload["output_format"] = output_format
        payload["num_images"] = 1
    else:
        payload["aspect_ratio"] = nearest_ratio(w, h)

    if ref_paths:
        endpoint = spec["edit"]
        payload["image_urls"] = [_data_uri(p) for p in ref_paths]
        # Fibo kallar fältet "instruction" (prompt accepteras som alias).
        payload["instruction" if model == "fibo-2" else "prompt"] = prompt
    else:
        endpoint = spec["t2i"]
        payload["prompt"] = prompt
    return endpoint, payload


def _image_url(resp: dict) -> str:
    """fal-svar: Klein → images[0].url; Fibo → image.url (och images[0])."""
    for img in [resp.get("image") or {}, *(resp.get("images") or [])]:
        if isinstance(img, dict) and img.get("url"):
            return img["url"]
    raise KeyError("ingen bild-url i svaret")


def _fetch_bytes(url: str, timeout: int) -> bytes:
    if url.startswith("data:"):
        _, _, b64 = url.partition(",")
        return base64.b64decode(b64)
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 — fal:s CDN-url
        return resp.read()


def generate_fal(
    model: str,
    prompt: str,
    *,
    ref_paths: list[Path],
    size: str,
    output_format: str,
    api_key: str,
    timeout: int,
    request: Callable[..., dict],
    error_cls: type[Exception],
) -> bytes:
    endpoint, payload = build_request(model, prompt, ref_paths, size, output_format)
    resp = request(
        f"{FAL_BASE.rstrip('/')}/{endpoint}",
        json.dumps(payload).encode("utf-8"),
        "application/json",
        f"Key {api_key}",
        timeout,
    )
    if any(resp.get("has_nsfw_concepts") or []):
        raise error_cls(f"{model}: fal:s säkerhetsfilter stoppade bilden (has_nsfw_concepts)", 400)
    try:
        data = _fetch_bytes(_image_url(resp), timeout)
    except KeyError:
        raise error_cls(f"Oväntat svar från fal: {json.dumps(resp)[:300]}") from None
    except OSError as exc:  # URLError vid nedladdning från fal:s CDN
        raise error_cls(f"Kunde inte hämta bilden från fal: {exc}") from None
    got = sniff_format(data)
    if got and got != output_format:
        raise error_cls(f"{model} levererade {got}, inte {output_format}")
    return data
