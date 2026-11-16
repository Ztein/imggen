"""Blindjämförelse: kör samma beställningar genom flera modeller och bygg en
HTML-sida där bilderna visas i slumpad ordning (A, B, C …) utan modellnamn.

    imggen-compare --file prompts.json
    imggen-compare --file prompts.json -m gpt-image-2.6-sunburst -m gpt-image-2.6-flare
    imggen-compare --prompt "furnish this room ..." --ref rum.jpg --id rum

Bilderna hamnar i <out>/<modell>/<id>.<ext> och sidan i <out>/index.html.
Klicka på den bild du tycker är bäst i varje rad; "Visa facit" avslöjar vilken
modell som är vilken och räknar ihop rösterna. Rösterna sparas i webbläsaren.
Redan genererade bilder återanvänds (--force för att göra om).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import random
import sys
import time
from pathlib import Path

from ._core import DEFAULT_SIZE, MODELS, ImageGenError, generate_batch, load_orders_file

# Alla modeller; de som saknar nyckel hoppas över automatiskt.
DEFAULT_COMPARE = ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare", "qwen-image-2.1", "flux-3-klein-replicate", "flux-3-klein", "fibo-2")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="imggen-compare", description=__doc__.split("\n\n")[0])
    p.add_argument("ids", nargs="*", help="Kör bara dessa id ur --file-kön.")
    p.add_argument("-f", "--file", help="prompts.json med sharedStyle/defaults/images.")
    p.add_argument("-p", "--prompt", help="Ad-hoc: en enda beställning.")
    p.add_argument("--id", default="image", help="id för ad-hoc-beställningen.")
    p.add_argument("--style", help="Gemensam stilrad (ersätter filens sharedStyle).")
    p.add_argument("-r", "--ref", action="append", default=None, metavar="BILD",
                   help="Referensbild. Kan upprepas.")
    p.add_argument("--size", default=None, help=f"Storlek (default {DEFAULT_SIZE} eller filens).")
    p.add_argument("-m", "--model", action="append", choices=MODELS, default=None,
                   help="Modell att ta med. Kan upprepas (default: alla som har nyckel).")
    p.add_argument("-o", "--out", default="out/compare", help="Utmapp (default out/compare).")
    p.add_argument("-c", "--concurrency", type=int, default=4, help="Parallella per modell (default 4).")
    p.add_argument("--force", action="store_true", help="Generera om även befintliga bilder.")
    return p


def _load_orders(args) -> tuple[str | None, dict, list[dict]]:
    if args.prompt:
        order = {"id": args.id, "prompt": args.prompt, "size": args.size or DEFAULT_SIZE}
        if args.ref:
            order["refs"] = args.ref
        return args.style, {}, [order]
    style, defaults, images = load_orders_file(args.file)
    if args.style:
        style = args.style
    if args.size:
        defaults = {**defaults, "size": args.size}
    base = Path(args.file).resolve().parent
    for coll in (defaults, *images):
        if coll.get("refs"):
            coll["refs"] = [r if Path(r).is_absolute() else str(base / r) for r in coll["refs"]]
    if args.ref:
        defaults = {**defaults, "refs": args.ref}
    if args.ids:
        images = [o for o in images if o["id"] in args.ids]
    return style, defaults, images


def build_page(out_dir: Path, models: list[str], orders: list[dict], defaults: dict,
               errors: dict[tuple[str, str], str]) -> Path:
    """Skriv index.html. Ordningen per rad slumpas men är stabil per id."""
    rows = []
    for o in orders:
        oid = o["id"]
        ext = o.get("output_format") or defaults.get("output_format") or "png"
        shuffled = list(models)
        random.Random(f"imggen-compare:{oid}").shuffle(shuffled)
        cells = []
        for i, m in enumerate(shuffled):
            img = out_dir / m / f"{oid}.{ext}"
            cells.append({
                "label": chr(ord("A") + i),
                "model": m,
                "src": os.path.relpath(img, out_dir) if img.exists() else None,
                "error": errors.get((m, oid)),
            })
        refs = o.get("refs") or defaults.get("refs") or []
        rows.append({
            "id": oid,
            "prompt": o["prompt"],
            "refs": [os.path.relpath(Path(r).resolve(), out_dir.resolve()) for r in refs],
            "cells": cells,
        })
    # Modellnamnen kodas så de inte syns vid en snabb titt i källkoden.
    blob = base64.b64encode(json.dumps(rows).encode("utf-8")).decode("ascii")
    page = _PAGE.replace("__DATA__", blob).replace("__TITLE__", html.escape(out_dir.name))
    path = out_dir / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not (args.file or args.prompt):
        _build_parser().print_help()
        return 1
    style, defaults, orders = _load_orders(args)
    if not orders:
        print("Inga beställningar att köra.", file=sys.stderr)
        return 1
    models = args.model or list(DEFAULT_COMPARE)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    errors: dict[tuple[str, str], str] = {}
    usable = []
    for m in models:
        print(f"🎨 {m}: {len(orders)} bild(er)")
        start = time.monotonic()
        try:
            results = generate_batch(orders, style=style, defaults=defaults, out_dir=out_dir / m,
                                     concurrency=args.concurrency, force=args.force, model=m)
        except ImageGenError as exc:  # t.ex. saknad nyckel för just den modellen
            print(f"   ⏭️  hoppar över {m}: {exc}", file=sys.stderr)
            continue
        usable.append(m)
        for r in results:
            if r.error:
                errors[(m, r.id)] = r.error
                print(f"   ❌ {r.id}: {r.error}", file=sys.stderr)
        ok = sum(1 for r in results if r.ok)
        skipped = sum(1 for r in results if r.skipped)
        print(f"   ✅ {ok} nya, {skipped} fanns redan, {len(results) - ok - skipped} fel "
              f"({time.monotonic() - start:.0f}s)")

    if len(usable) < 2:
        print("Minst två modeller behövs för en jämförelse.", file=sys.stderr)
        return 1
    page = build_page(out_dir, usable, orders, defaults, errors)
    print(f"\nÖppna {page} i webbläsaren.")
    return 1 if errors else 0


_PAGE = """<!doctype html>
<html lang="sv"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blindjämförelse · __TITLE__</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1b;--quiet:#6b6a66;--line:#dddbd4;--pick:#2563eb}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#21211f;--ink:#ecebe7;--quiet:#a3a19b;--line:#383733;--pick:#60a5fa}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
h1{font-size:17px;margin:0 auto 0 0}button{font:inherit;padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
#tally{color:var(--quiet)}main{padding:16px;max-width:1400px;margin:0 auto}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:16px}
.prompt{color:var(--quiet);margin:4px 0 12px;white-space:pre-wrap}.refs img{height:72px;border-radius:6px;margin-right:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
figure{margin:0;border:2px solid transparent;border-radius:10px;padding:4px;cursor:pointer}
figure.picked{border-color:var(--pick)}figure img{width:100%;border-radius:6px;display:block}
figcaption{display:flex;justify-content:space-between;padding:6px 2px 0;font-weight:600}
.model{font-weight:400;color:var(--quiet);display:none}body.revealed .model{display:inline}
.err{padding:24px;color:var(--quiet);font-size:13px;border:1px dashed var(--line);border-radius:6px}
</style></head><body>
<header><h1>Blindjämförelse</h1><span id="tally"></span>
<button id="reveal">Visa facit</button><button id="reset">Nollställ röster</button></header>
<main id="rows"></main>
<script>
const rows = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob("__DATA__"), c => c.charCodeAt(0))));
const KEY = "imggen-compare:" + location.pathname;
let votes = {};
try { votes = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(votes)); } catch (e) {} };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function render() {
  const main = document.getElementById("rows");
  main.innerHTML = rows.map(r => `<section><strong>${esc(r.id)}</strong>
    <div class="prompt">${esc(r.prompt)}</div>
    ${r.refs.length ? `<div class="refs">${r.refs.map(s => `<img src="${esc(s)}" alt="referens">`).join("")}</div>` : ""}
    <div class="grid">${r.cells.map(c => `<figure data-row="${esc(r.id)}" data-label="${c.label}" class="${votes[r.id] === c.label ? "picked" : ""}">
      ${c.src ? `<img src="${esc(c.src)}" alt="${c.label}" loading="lazy">` : `<div class="err">${esc(c.error || "ingen bild")}</div>`}
      <figcaption><span>${c.label}</span><span class="model">${esc(c.model)}</span></figcaption></figure>`).join("")}</div></section>`).join("");
  tally();
}
function tally() {
  const n = Object.keys(votes).length;
  let text = `${n} av ${rows.length} rader röstade`;
  if (document.body.classList.contains("revealed")) {
    const wins = {};
    rows.forEach(r => { const c = r.cells.find(c => c.label === votes[r.id]); if (c) wins[c.model] = (wins[c.model] || 0) + 1; });
    text += " · " + (Object.entries(wins).sort((a, b) => b[1] - a[1]).map(([m, w]) => `${m}: ${w}`).join(", ") || "inga röster");
  }
  document.getElementById("tally").textContent = text;
}
document.addEventListener("click", e => {
  const f = e.target.closest("figure");
  if (!f) return;
  votes[f.dataset.row] = votes[f.dataset.row] === f.dataset.label ? undefined : f.dataset.label;
  if (!votes[f.dataset.row]) delete votes[f.dataset.row];
  save(); render();
});
document.getElementById("reveal").onclick = e => {
  document.body.classList.toggle("revealed");
  e.target.textContent = document.body.classList.contains("revealed") ? "Dölj facit" : "Visa facit";
  tally();
};
document.getElementById("reset").onclick = () => { votes = {}; save(); render(); };
render();
</script></body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
