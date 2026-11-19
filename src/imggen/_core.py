"""Kärnlogik: generera bilder och spara dem.

Standardmodellen är OpenAI:s gpt-image-2.6-sunburst (gpt-image-2.6-flare är den
snabbare varianten; gpt-image-2 stängs av 2027-02-10). Öppna modeller nås med samma anrop —
välj med ``model=``: via Replicate (Qwen-Image-2.1, FLUX 3 Image Klein) eller
via fal.ai (FLUX 3 Image Klein, Fibo 2.0).

Inga externa beroenden — bara standardbiblioteket.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

from . import _fal, _replicate

# gpt-image-2 är deprecated hos OpenAI och stängs av 2027-02-10 — kvar tills dess.
DEFAULT_MODEL = "gpt-image-2.6-sunburst"
OPENAI_MODELS = ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare", "gpt-image-2")
MODELS = OPENAI_MODELS + tuple(_replicate.REPLICATE_MODELS) + tuple(_fal.FAL_MODELS)
ENDPOINT = "https://api.openai.com/v1/images/generations"
EDIT_ENDPOINT = "https://api.openai.com/v1/images/edits"
DEFAULT_SIZE = "1024x1536"
DEFAULT_TIMEOUT = 300  # bildgenerering kan ta ett par minuter

_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


class ImageGenError(RuntimeError):
    """Fel vid bildgenerering (t.ex. API-fel eller saknad nyckel).

    ``status`` är uppströms HTTP-status (OpenAI, Replicate eller fal) om felet kom därifrån
    (t.ex. 429 vid rate limit/slut på kvot), annars None.
    """

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


def key_env_for(model: str) -> str:
    """Vilken miljövariabel som håller nyckeln för en modell."""
    if model in _replicate.REPLICATE_MODELS:
        return "REPLICATE_API_TOKEN"
    return "FAL_KEY" if model in _fal.FAL_MODELS else "OPENAI_API_KEY"


def resolve_api_key(api_key: Optional[str] = None, env_var: str = "OPENAI_API_KEY") -> str:
    """Hämta nyckel: argument > miljövariabel ``env_var`` > .env i cwd."""
    if api_key:
        return api_key
    env = os.environ.get(env_var)
    if env:
        return env
    dotenv = Path.cwd() / ".env"
    if dotenv.exists():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            if key.strip() == env_var:
                return val.strip().strip("'\"")
    raise ImageGenError(
        f"Ingen {env_var} hittades. Sätt miljövariabeln, skicka api_key=..., "
        "eller lägg den i en .env-fil."
    )


# Uppströmsfel värda ett nytt försök. 429 räknas hit UTOM när kvoten är slut
# (insufficient_quota) — det ska nå klienten direkt som en tydlig signal.
_RETRY_STATUSES = {500, 502, 503, 504}


def _request(
    url: str, data: bytes, content_type: str, auth: str, timeout: int, retries: int = 2
) -> dict:
    """POST med omförsök. ``auth`` är hela Authorization-värdet ("Bearer …"/"Key …")."""
    last_err: Optional[ImageGenError] = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Content-Type": content_type,
                "Authorization": auth,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_err = ImageGenError(f"API {exc.code}: {body[:400]}", status=exc.code)
            retryable = exc.code in _RETRY_STATUSES or (
                exc.code == 429 and "insufficient_quota" not in body
            )
            if not retryable:
                break
        except urllib.error.URLError as exc:
            last_err = ImageGenError(f"Nätverksfel: {exc.reason}")
        if attempt < retries:
            time.sleep(5 * (attempt + 1))
    raise last_err from None


def _encode_multipart(fields: dict, files: list[tuple[str, Path]]) -> tuple[bytes, str]:
    """Bygg en multipart/form-data-kropp (stdlib har ingen färdig encoder)."""
    boundary = "imggen" + os.urandom(12).hex()
    buf = bytearray()

    def add(text: str) -> None:
        buf.extend(text.encode("utf-8"))

    for name, value in fields.items():
        add(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n')
    for field, path in files:
        mime = _MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")
        add(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
            f'filename="{path.name}"\r\nContent-Type: {mime}\r\n\r\n'
        )
        buf.extend(path.read_bytes())
        add("\r\n")
    add(f"--{boundary}--\r\n")
    return bytes(buf), boundary


@dataclass
class GenerateResult:
    """Resultatet av en generering.

    ``image`` är bild-bytes. ``path`` är sökvägen om ``out_path`` angavs, annars
    None. ``usage`` är leverantörens rapporterade förbrukning, eller None när
    leverantören inte rapporterar någon — aldrig en gissning:

    - OpenAI: ``{"provider": "openai", "model", "unit": "tokens"}`` plus OpenAI:s
      ``usage`` oförändrad (``input_tokens``, ``input_tokens_details.text_tokens``/
      ``image_tokens``, ``output_tokens``, ``output_tokens_details``, ``total_tokens``).
      Referensbilder syns som ``input_tokens_details.image_tokens``.
    - Replicate: ``{"provider": "replicate", "model", "unit": "seconds",
      "predict_time"}`` (GPU-sekunder) när Replicate rapporterar det.
    - fal: None.
    """

    image: bytes
    usage: Optional[dict] = None
    path: Optional[Path] = None


def generate(
    prompt: str,
    *,
    refs: Optional[Iterable[os.PathLike | str]] = None,
    style: Optional[str] = None,
    size: str = DEFAULT_SIZE,
    quality: str = "high",
    background: str = "opaque",
    output_format: str = "png",
    input_fidelity: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    out_path: Optional[os.PathLike | str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> bytes | Path:
    """Generera en bild.

    Returnerar bild-bytes. Om ``out_path`` anges skrivs filen och sökvägen
    (``Path``) returneras i stället. Behöver du förbrukningen (tokens): använd
    ``generate_result`` med samma argument.

    ``style`` klistras in före prompten (den gemensamma stilraden) om den anges.

    ``refs`` är sökvägar till referensbilder (png/jpeg/webp) som skickas med som
    grund — t.ex. ett rumsfoto att möblera om eller en stilreferens. Med refs
    används edits-endpointen i stället för generations. ``input_fidelity`` skickas
    vidare om satt, men OBS: ingen av OpenAI-modellerna här (gpt-image-2.6-*,
    gpt-image-2) stöder parametern — OpenAI svarar 400. Den fanns i gpt-image-1.

    ``model`` väljer backend: ``gpt-image-2.6-sunburst`` (default), den snabbare
    ``gpt-image-2.6-flare`` eller ``gpt-image-2`` (avstängs 2027-02-10) — alla
    OpenAI, nyckel OPENAI_API_KEY —
    en öppen modell via Replicate — ``qwen-image-2.1`` / ``flux-3-klein-replicate``
    (nyckel REPLICATE_API_TOKEN) — eller via fal.ai — ``flux-3-klein`` /
    ``fibo-2`` (nyckel FAL_KEY). ``api_key`` tolkas som nyckeln för vald
    leverantör. De öppna modellerna stöder inte transparent bakgrund;
    ``quality`` och ``input_fidelity`` ignoreras.
    """
    res = generate_result(
        prompt, refs=refs, style=style, size=size, quality=quality, background=background,
        output_format=output_format, input_fidelity=input_fidelity, model=model,
        api_key=api_key, out_path=out_path, timeout=timeout,
    )
    return res.path if res.path is not None else res.image


def generate_result(
    prompt: str,
    *,
    refs: Optional[Iterable[os.PathLike | str]] = None,
    style: Optional[str] = None,
    size: str = DEFAULT_SIZE,
    quality: str = "high",
    background: str = "opaque",
    output_format: str = "png",
    input_fidelity: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    out_path: Optional[os.PathLike | str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> GenerateResult:
    """Som ``generate``, men returnerar ``GenerateResult`` med bild och förbrukning."""
    if model not in MODELS:
        raise ValueError(f"Okänd modell {model!r}. Välj bland: {', '.join(MODELS)}")
    api_key = resolve_api_key(api_key, key_env_for(model))
    full_prompt = f"{style}\n\n{prompt}" if style else prompt

    ref_paths = [Path(r) for r in refs] if refs else []
    missing = [str(p) for p in ref_paths if not p.is_file()]
    if missing:
        raise ImageGenError(f"Referensbild saknas: {', '.join(missing)}")

    if model not in OPENAI_MODELS and background == "transparent":
        raise ValueError(f"{model} stöder inte transparent bakgrund — använd en OpenAI-modell")
    if model in _replicate.REPLICATE_MODELS:
        image_bytes, usage = _replicate.generate_replicate(
            model, full_prompt, ref_paths=ref_paths, size=size, output_format=output_format,
            api_key=api_key, timeout=timeout, error_cls=ImageGenError,
        )
        return _result(image_bytes, usage, out_path)
    if model in _fal.FAL_MODELS:
        image_bytes = _fal.generate_fal(
            model, full_prompt, ref_paths=ref_paths, size=size, output_format=output_format,
            api_key=api_key, timeout=timeout, request=_request, error_cls=ImageGenError,
        )
        return _result(image_bytes, None, out_path)  # fal rapporterar ingen förbrukning

    auth = f"Bearer {api_key}"
    if ref_paths:
        fields = {
            "model": model,
            "prompt": full_prompt,
            "size": size,
            "quality": quality,
            "background": background,
            "output_format": output_format,
            "n": "1",
        }
        if input_fidelity:
            fields["input_fidelity"] = input_fidelity
        body, boundary = _encode_multipart(fields, [("image[]", p) for p in ref_paths])
        resp = _request(
            EDIT_ENDPOINT, body, f"multipart/form-data; boundary={boundary}", auth, timeout
        )
    else:
        payload = {
            "model": model,
            "prompt": full_prompt,
            "size": size,
            "quality": quality,
            "background": background,
            "output_format": output_format,
            "n": 1,
        }
        resp = _request(
            ENDPOINT, json.dumps(payload).encode("utf-8"), "application/json", auth, timeout
        )
    try:
        b64 = resp["data"][0]["b64_json"]
    except (KeyError, IndexError):
        raise ImageGenError(f"Oväntat svar: {json.dumps(resp)[:300]}") from None
    usage = resp.get("usage")
    if isinstance(usage, dict):
        usage = {"provider": "openai", "model": model, "unit": "tokens", **usage}
    else:
        usage = None
    return _result(base64.b64decode(b64), usage, out_path)


def _result(
    image_bytes: bytes, usage: Optional[dict], out_path: Optional[os.PathLike | str]
) -> GenerateResult:
    path = None
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(image_bytes)
    return GenerateResult(image=image_bytes, usage=usage, path=path)


@dataclass
class BatchResult:
    id: str
    path: Optional[Path] = None
    error: Optional[str] = None
    skipped: bool = False
    usage: Optional[dict] = None  # se GenerateResult.usage

    @property
    def ok(self) -> bool:
        return self.error is None and not self.skipped


def generate_batch(
    orders: Iterable[dict],
    *,
    style: Optional[str] = None,
    defaults: Optional[dict] = None,
    out_dir: os.PathLike | str = "out",
    concurrency: int = 10,
    force: bool = False,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    on_event: Optional[Callable[[str, BatchResult | dict], None]] = None,
) -> list[BatchResult]:
    """Generera många bilder parallellt (upp till ``concurrency`` samtidigt).

    Varje ``order`` är en dict med minst ``id`` och ``prompt``, plus valfria
    ``size``/``quality``/``background``/``output_format``/``styleOverride``/
    ``refs`` (lista med sökvägar till referensbilder)/``input_fidelity``.

    ``on_event(kind, payload)`` anropas för progress med kind i
    {"start", "done", "error", "skip"}.
    """
    defaults = defaults or {}
    orders = list(orders)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = resolve_api_key(api_key, key_env_for(model))

    def emit(kind: str, payload):
        if on_event:
            on_event(kind, payload)

    def worker(order: dict) -> BatchResult:
        oid = order["id"]
        ext = order.get("output_format") or defaults.get("output_format") or "png"
        out_path = out_dir / f"{oid}.{ext}"
        if not force and out_path.exists():
            res = BatchResult(id=oid, path=out_path, skipped=True)
            emit("skip", res)
            return res
        emit("start", BatchResult(id=oid))
        try:
            saved = generate_result(
                order["prompt"],
                refs=order.get("refs") or defaults.get("refs"),
                style=order.get("styleOverride", style),
                input_fidelity=order.get("input_fidelity") or defaults.get("input_fidelity"),
                size=order.get("size") or defaults.get("size") or DEFAULT_SIZE,
                quality=order.get("quality") or defaults.get("quality") or "high",
                background=order.get("background") or defaults.get("background") or "opaque",
                output_format=ext,
                model=model,
                api_key=key,
                out_path=out_path,
            )
            res = BatchResult(id=oid, path=saved.path, usage=saved.usage)
            emit("done", res)
            return res
        except Exception as exc:  # noqa: BLE001 — rapportera per bild, stoppa inte batchen
            res = BatchResult(id=oid, error=str(exc))
            emit("error", res)
            return res

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return list(pool.map(worker, orders))


def load_orders_file(path: os.PathLike | str) -> tuple[Optional[str], dict, list[dict]]:
    """Läs en prompts.json och returnera (sharedStyle, defaults, images)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("sharedStyle"), data.get("defaults", {}), data.get("images", [])
