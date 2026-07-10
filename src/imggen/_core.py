"""Kärnlogik: anropa OpenAI:s bildmodell (gpt-image-2) och spara bilder.

Inga externa beroenden — bara standardbiblioteket.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

DEFAULT_MODEL = "gpt-image-2"
ENDPOINT = "https://api.openai.com/v1/images/generations"
DEFAULT_SIZE = "1024x1536"
DEFAULT_TIMEOUT = 300  # bildgenerering kan ta ett par minuter


class ImageGenError(RuntimeError):
    """Fel vid bildgenerering (t.ex. API-fel eller saknad nyckel)."""


def resolve_api_key(api_key: Optional[str] = None) -> str:
    """Hämta nyckel: argument > miljövariabel OPENAI_API_KEY > .env i cwd."""
    if api_key:
        return api_key
    env = os.environ.get("OPENAI_API_KEY")
    if env:
        return env
    dotenv = Path.cwd() / ".env"
    if dotenv.exists():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            if key.strip() == "OPENAI_API_KEY":
                return val.strip().strip("'\"")
    raise ImageGenError(
        "Ingen OPENAI_API_KEY hittades. Sätt miljövariabeln, skicka api_key=..., "
        "eller lägg den i en .env-fil."
    )


def _post(payload: dict, api_key: str, timeout: int) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        ENDPOINT,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise ImageGenError(f"API {exc.code}: {body[:400]}") from None
    except urllib.error.URLError as exc:
        raise ImageGenError(f"Nätverksfel: {exc.reason}") from None


def generate(
    prompt: str,
    *,
    style: Optional[str] = None,
    size: str = DEFAULT_SIZE,
    quality: str = "high",
    background: str = "opaque",
    output_format: str = "png",
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    out_path: Optional[os.PathLike | str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> bytes | Path:
    """Generera en bild.

    Returnerar bild-bytes. Om ``out_path`` anges skrivs filen och sökvägen
    (``Path``) returneras i stället.

    ``style`` klistras in före prompten (den gemensamma stilraden) om den anges.
    """
    api_key = resolve_api_key(api_key)
    full_prompt = f"{style}\n\n{prompt}" if style else prompt
    payload = {
        "model": model,
        "prompt": full_prompt,
        "size": size,
        "quality": quality,
        "background": background,
        "output_format": output_format,
        "n": 1,
    }
    resp = _post(payload, api_key, timeout)
    try:
        b64 = resp["data"][0]["b64_json"]
    except (KeyError, IndexError):
        raise ImageGenError(f"Oväntat svar: {json.dumps(resp)[:300]}") from None
    image_bytes = base64.b64decode(b64)

    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(image_bytes)
        return out
    return image_bytes


@dataclass
class BatchResult:
    id: str
    path: Optional[Path] = None
    error: Optional[str] = None
    skipped: bool = False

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
    ``size``/``quality``/``background``/``output_format``/``styleOverride``.

    ``on_event(kind, payload)`` anropas för progress med kind i
    {"start", "done", "error", "skip"}.
    """
    defaults = defaults or {}
    orders = list(orders)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = resolve_api_key(api_key)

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
            saved = generate(
                order["prompt"],
                style=order.get("styleOverride", style),
                size=order.get("size") or defaults.get("size") or DEFAULT_SIZE,
                quality=order.get("quality") or defaults.get("quality") or "high",
                background=order.get("background") or defaults.get("background") or "opaque",
                output_format=ext,
                model=model,
                api_key=key,
                out_path=out_path,
            )
            res = BatchResult(id=oid, path=Path(saved))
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
