"""Kommandorads-gränssnitt för imggen.

    imggen --file prompts.json                 # kör alla i kön som saknas
    imggen --file prompts.json --force id1 id2 # tvinga om, bara vissa id
    imggen --prompt "a calm clay fox" --id fox # ad-hoc, en bild
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ._core import (
    DEFAULT_MODEL,
    DEFAULT_SIZE,
    MODELS,
    BatchResult,
    ImageGenError,
    generate_batch,
    load_orders_file,
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="imggen",
        description="Generera bilder med gpt-image-2.6 eller öppna modeller via Replicate/fal.ai "
        "(parallellt, med gemensam stil).",
    )
    p.add_argument("ids", nargs="*", help="Kör bara dessa id ur --file-kön.")
    p.add_argument("-f", "--file", help="prompts.json med sharedStyle/defaults/images.")
    p.add_argument("-p", "--prompt", help="Ad-hoc: generera en bild direkt från denna prompt.")
    p.add_argument("--id", help="id/filnamn för ad-hoc-bilden (default 'image').")
    p.add_argument("--style", help="Gemensam stilrad som klistras in före prompten.")
    p.add_argument(
        "-r", "--ref", action="append", default=None, metavar="BILD",
        help="Referensbild (png/jpeg/webp) som grund. Kan upprepas för flera.",
    )
    p.add_argument(
        "--input-fidelity", choices=["low", "high"], default=None,
        help="'high' bevarar mer detalj från referensbilderna. Stöds INTE av OpenAI-modellerna (400).",
    )
    p.add_argument("--size", default=None, help=f"Bildstorlek (default {DEFAULT_SIZE} eller filens defaults).")
    p.add_argument("--quality", default=None, help="low / medium / high / auto.")
    p.add_argument("-o", "--out", default="out", help="Utmapp (default ./out).")
    p.add_argument("-c", "--concurrency", type=int, default=10, help="Antal parallella (default 10).")
    p.add_argument("--force", action="store_true", help="Gör om även bilder som redan finns.")
    p.add_argument(
        "-m", "--model", default=DEFAULT_MODEL, choices=MODELS,
        help=f"Modell (default {DEFAULT_MODEL}). qwen-image-2.1/flux-3-klein-replicate kräver "
        "REPLICATE_API_TOKEN; flux-3-klein/fibo-2 kräver FAL_KEY.",
    )
    return p


def _make_reporter():
    counters = {"done": 0, "error": 0}

    def report(kind: str, res: BatchResult):
        if kind == "start":
            print(f"⏳ start  {res.id}")
        elif kind == "skip":
            print(f"⏭️  {res.id} finns redan — hoppar över (--force för att göra om).")
        elif kind == "done":
            counters["done"] += 1
            print(f"✅ klar   {res.id}  → {res.path}")
        elif kind == "error":
            counters["error"] += 1
            print(f"❌ fel    {res.id}: {res.error}", file=sys.stderr)

    return report, counters


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # Bygg kön
    if args.prompt:
        style = args.style
        defaults = {}
        orders = [{
            "id": args.id or "image",
            "prompt": args.prompt,
            "size": args.size or DEFAULT_SIZE,
        }]
        if args.quality:
            orders[0]["quality"] = args.quality
        if args.ref:
            orders[0]["refs"] = args.ref
        if args.input_fidelity:
            orders[0]["input_fidelity"] = args.input_fidelity
    elif args.file:
        style, defaults, images = load_orders_file(args.file)
        if args.style:
            style = args.style
        if args.size:
            defaults = {**defaults, "size": args.size}
        # Relativa referenssökvägar i filen tolkas relativt filens mapp.
        base = Path(args.file).resolve().parent
        for coll in (defaults, *images):
            if coll.get("refs"):
                coll["refs"] = [
                    r if Path(r).is_absolute() else str(base / r) for r in coll["refs"]
                ]
        if args.quality:
            defaults = {**defaults, "quality": args.quality}
        if args.ref:
            defaults = {**defaults, "refs": args.ref}
        if args.input_fidelity:
            defaults = {**defaults, "input_fidelity": args.input_fidelity}
        orders = [o for o in images if o["id"] in args.ids] if args.ids else images
        if not orders:
            if not images:
                print("Kön i filen är tom. Lägg till beställningar i \"images\".")
                return 0
            print(f"Inga id matchade. Tillgängliga: {', '.join(o['id'] for o in images)}", file=sys.stderr)
            return 1
    else:
        _build_parser().print_help()
        return 1

    report, counters = _make_reporter()
    n_par = min(args.concurrency, len(orders))
    print(f"🎨 {args.model}: {len(orders)} bild(er), {n_par} parallellt.\n")
    start = time.monotonic()
    try:
        generate_batch(
            orders,
            style=style,
            defaults=defaults,
            out_dir=args.out,
            concurrency=args.concurrency,
            force=args.force,
            model=args.model,
            on_event=report,
        )
    except ImageGenError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1

    secs = time.monotonic() - start
    print(
        f"\nKlart på {secs:.0f}s — {counters['done']} lyckades, "
        f"{counters['error']} misslyckades. Bilderna ligger i {Path(args.out)}/"
    )
    return 1 if counters["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
