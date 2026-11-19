# imggen

Generera bilder med OpenAI:s bildmodeller **`gpt-image-2.6-sunburst`** och
**`gpt-image-2.6-flare`** ("Image 2.6") — eller med
öppna modeller via Replicate (**Qwen-Image-2.1**, **FLUX 3 Image Klein**) och
fal.ai (**FLUX 3 Image Klein**, **Fibo 2.0**) — med en
**gemensam stilrad** så att alla bilder hänger ihop. Kör **upp till 10 parallellt**.
CLI **och** importbart bibliotek. **Inga externa beroenden** — bara Python 3.9+.

## Installation

Direkt från GitHub (ett annat projekt drar in det så här):

```bash
pip install git+https://github.com/<user>/imggen.git
```

Eller lokalt under utveckling:

```bash
pip install -e .
```

## Nyckel

Sätts via miljövariabel, argument, eller `.env` i arbetsmappen:

```bash
export OPENAI_API_KEY=sk-...
export REPLICATE_API_TOKEN=r8_...   # qwen-image-2.1, flux-3-klein-replicate
export FAL_KEY=...                  # flux-3-klein, fibo-2
```

## Modeller

Välj med `model=` / `--model`. Default är `gpt-image-2.6-sunburst`.

> **`gpt-image-2` är deprecated** — OpenAI stänger av den **2027-02-10**. Den går att
> välja fram till dess, men byt till `gpt-image-2.6-sunburst` eller `-flare`.

| `model` | Leverantör | Nyckel | Referensbilder | Storlek | Format |
|---------|------------|--------|----------------|---------|--------|
| `gpt-image-2.6-sunburst` | OpenAI — detaljrik, för krävande bilder och retusch (default) | `OPENAI_API_KEY` | flera | godtycklig, multiplar av 16 | png / jpeg / webp, transparent |
| `gpt-image-2.6-flare` | OpenAI — snabbare (≈2–3× vid låg kvalitet), vardagsbilder | `OPENAI_API_KEY` | flera | godtycklig, multiplar av 16 | png / jpeg / webp, transparent |
| `gpt-image-2` | OpenAI — **avstängs 2027-02-10** | `OPENAI_API_KEY` | flera | godtycklig, multiplar av 16 | png / jpeg / webp, transparent |
| `qwen-image-2.1` | Replicate (Alibaba, öppna vikter, körs på H100) | `REPLICATE_API_TOKEN` | upp till 10 | avrundas till multiplar av 32 | png / webp |
| `flux-3-klein-replicate` | Replicate (Black Forest Labs, körs på L40S) | `REPLICATE_API_TOKEN` | **inga** (bara text-till-bild) | multiplar av 16, max 4 MP | png |
| `flux-3-klein` | fal.ai (Black Forest Labs, öppna vikter) | `FAL_KEY` | upp till 10 | exakt, 256–4096 px per sida | png / jpeg / webp |
| `fibo-2` | fal.ai (Bria, öppna vikter) | `FAL_KEY` | 1–4 | närmaste bildformat vid ≈1 MP | bara png |

De öppna modellerna stöder inte `background="transparent"` och ignorerar
`quality`/`input_fidelity`. Med referensbilder: skriv prompten som en beskrivning
av målbilden och hänvisa till bilderna i ordning ("the first image", "the second
image"). Hos fal skickas bilderna med `sync_mode`, så de sparas inte i fal:s
historik. Hos Replicate går referensbilder under 1 MB som data-URI, större laddas
upp via Replicates Files-API. Replicate tar betalt per GPU-sekund; ett konto utan
krediter ger 402 (skicka inte om förrän kontot är påfyllt).

Licens för vikterna (spelar roll först om något ska bli produktion): FLUX 3 Klein
är fri för kommersiellt bruk under 5 MUSD i årsomsättning; Qwen-Image-2.1 och
Fibo 2.0 är icke-kommersiella (forskning/utvärdering) för egen drift.

## Använd som bibliotek

```python
from imggen import generate, generate_batch

CLAY = ("Handmade claymation / stop-motion style, sculpted from modeling clay "
        "with visible fingerprints, soft warm studio lighting, shallow depth of "
        "field, earthy muted palette on a beige backdrop.")

# En bild → bytes
data = generate("a calm clay fox reading a report", style=CLAY)

# En bild → sparad fil (returnerar Path)
generate("a calm clay fox reading a report", style=CLAY, out_path="out/fox.png")

# Med referensbilder som grund (t.ex. ett rumsfoto att möblera om)
generate(
    "Furnish this room in Scandinavian style with oak floor and a light grey sofa",
    refs=["rum.jpg", "stilreferens.png"],
    out_path="out/rum-ny.png",
)

# Öppen modell via fal.ai — samma anrop
generate("Furnish this room in Scandinavian style", refs=["rum.jpg"],
         model="flux-3-klein", out_path="out/rum-klein.png")

# Många parallellt
results = generate_batch(
    [
        {"id": "fox", "prompt": "a calm clay fox reading a report"},
        {"id": "owl", "prompt": "a clay owl at a laptop"},
    ],
    style=CLAY,
    out_dir="out",
    concurrency=10,
)
for r in results:
    print(r.id, "→", r.path if r.ok else r.error)
```

### `generate(...)`
| param | default | betydelse |
|-------|---------|-----------|
| `prompt` | — | motivbeskrivning (engelska funkar bäst) |
| `refs` | `None` | sökvägar till referensbilder (png/jpeg/webp) som grund — då används edits-endpointen |
| `input_fidelity` | `None` | **stöds ej av OpenAI-modellerna** (gpt-image-2.6-*, gpt-image-2 — OpenAI svarar 400) — fanns i gpt-image-1; skicka inte |
| `style` | `None` | gemensam stilrad, klistras in före prompten |
| `size` | `1024x1536` | godtycklig, kanter i multiplar av 16 (t.ex. `1280x960`, `1024x1024`) |
| `quality` | `high` | `low` / `medium` / `high` / `auto` |
| `background` | `opaque` | `opaque` / `transparent` |
| `output_format` | `png` | `png` / `jpeg` / `webp` |
| `model` | `gpt-image-2.6-sunburst` | se [Modeller](#modeller) |
| `out_path` | `None` | om satt: skriv fil och returnera `Path`, annars returnera `bytes` |
| `api_key` | `None` | annars miljövariabel / `.env` |

`generate_batch(orders, ...)` tar en lista av dicts (`id` + `prompt` + valfria fält),
kör dem parallellt och returnerar `BatchResult`-objekt (`.id`, `.path`, `.error`, `.ok`,
`.usage`).
Varje order kan ha `styleOverride` för att avvika från den gemensamma stilen.

### Förbrukning och faktisk kostnad: `generate_result(...)`

`generate_result` tar samma argument som `generate` men returnerar ett
`GenerateResult` med `.image` (bytes), `.path` (om `out_path` angavs) och
`.usage`: det leverantören rapporterade att bilden drog.

```python
from imggen import generate_result

res = generate_result("a cozy reading nook", refs=["rum.jpg"], quality="low")
res.usage
# {"provider": "openai", "model": "gpt-image-2.6-sunburst", "unit": "tokens",
#  "input_tokens": 1043, "input_tokens_details": {"image_tokens": 1024, "text_tokens": 19},
#  "output_tokens": 824, "output_tokens_details": {"image_tokens": 824, "text_tokens": 0},
#  "total_tokens": 1867}
```

| Leverantör | `usage` |
|------------|---------|
| OpenAI | `provider`, `model`, `unit: "tokens"` plus OpenAI:s `usage` oförändrad. Referensbilder syns som `input_tokens_details.image_tokens` |
| Replicate | `provider`, `model`, `unit: "seconds"`, `predict_time` (GPU-sekunder), när Replicate rapporterar det |
| fal.ai | `None`: fal rapporterar ingen förbrukning |

Faktisk kostnad = tokens × tokenpriset för modellen. För gpt-image-2.6 (Sunburst
och Flare, samma pris) är det text in $5, bild in $8 och bild ut $30 per 1M tokens
(november 2026). Imggen räknar inte ut kostnaden själv, eftersom priserna ändras;
klienten håller prislistan. `usage` är `None` när inget rapporterades, aldrig en
gissning och aldrig 0.

## Använd som CLI

```bash
# En bild direkt
imggen --prompt "a calm clay fox reading a report" --id fox --style "$CLAY"

# Med referensbilder som grund (upprepa --ref för flera)
imggen --prompt "Furnish this room in Scandinavian style" \
  --ref rum.jpg --ref stilreferens.png --id rum-ny

# En hel kö från en fil (se prompts.json)
imggen --file prompts.json                 # alla som saknas i out/
imggen --file prompts.json --force id1 id2  # tvinga om, bara vissa id
imggen --file prompts.json -c 6             # 6 parallella i stället för 10
imggen --file prompts.json -m flux-3-klein -o out/klein   # öppen modell
```

## Blindjämförelse mellan modeller

`imggen-compare` kör samma beställningar genom flera modeller och bygger en
HTML-sida där bilderna visas i slumpad ordning (A, B, C) utan modellnamn. Klicka
på bästa bilden i varje rad; "Visa facit" avslöjar modellerna och räknar ihop.

```bash
imggen-compare --file prompts.json                       # alla modeller som har nyckel
imggen-compare --file prompts.json -m gpt-image-2.6-sunburst -m gpt-image-2.6-flare
imggen-compare --prompt "Furnish this room ..." --ref rum.jpg --id rum
```

Bilderna hamnar i `out/compare/<modell>/<id>.png`, sidan i `out/compare/index.html`.
Befintliga bilder återanvänds (`--force` gör om). En modell utan nyckel hoppas över.

### `prompts.json`-format
```json
{
  "sharedStyle": "... gemensam stilrad ...",
  "defaults": { "size": "1024x1536", "quality": "high", "output_format": "png" },
  "images": [
    { "id": "min-bild", "prompt": "engelsk motivbeskrivning", "size": "1024x1536" },
    { "id": "med-referens", "prompt": "furnish this room ...",
      "refs": ["rum.jpg"] }
  ]
}
```

`refs` kan även ligga i `defaults` (gäller då alla bilder). Relativa sökvägar i
filen tolkas relativt filens mapp; `--ref` på kommandoraden relativt arbetsmappen.

Den medföljande [`prompts.json`](prompts.json) innehåller ett färdigt exempel
(clay-stil + en uppsättning motiv).

## Kör som server (HTTP-API)

`imggen-server` startar ett litet HTTP-API (bara stdlib) så att andra processer
kan generera bilder utan egen nyckel — nyckeln ligger hos servern:

```bash
imggen-server --host 127.0.0.1 --port 8811
```

- `GET /healthz` → `{"ok": true, "models": [...], ...}` — `models` = de som har nyckel
- `POST /generate` med JSON: `prompt` (krävs), `model` (default `gpt-image-2.6-sunburst`; se
  [Modeller](#modeller) — de öppna kräver respektive nyckel på servern), `style`, `size`, `quality`,
  `background`, `output_format`, `refs`
  (lista av `{"b64": "<base64>", "name": "rum.jpg"}` eller rena base64-strängar)
  och `response` (`image` = råa bildbytes, default; `json` = `{"b64", "output_format", "usage"}`).
- Förbrukningen (se [ovan](#förbrukning-och-faktisk-kostnad-generate_result)) kommer med i
  varje lyckat svar: som fältet `usage` i JSON-svaret, och som svarsheadern
  `X-Imggen-Usage` (kompakt JSON) när svaret är råa bildbytes. `null` betyder att
  leverantören inte rapporterade något. Saknas headern helt är servern äldre än 0.6.0.

Servern har ingen egen auth — kör den bara på localhost eller bakom ett privat
nät (t.ex. Tailscale), aldrig öppet mot internet.

### Felsemantik

Fel returneras som JSON `{"error", "upstream_status"?, "hint"?}`:

- **400** — fel i din request (saknad prompt, ogiltig base64, okänd modell,
  fal:s valideringsfel 422 …).
- **429** — OpenAI-begränsning. Fältet `reason` säger vilken:
  `"quota"` = pengar/kvot slut — **skicka inte om**, kontot behöver påfyllning;
  `"rate_limit"` = för högt tempo — sakta ner och försök igen.
- **502** — annat OpenAI-fel. Transienta 5xx har redan fått automatiska
  omförsök på servern (2 extra försök med backoff) innan du ser felet.

### Innehållsfiltret (viktigt vid felsökning)

OpenAI maskerar sitt innehållsfilter som ett generiskt `server_error` (500) —
samma felkod som tillfälliga driftstörningar. Tumregel: **failar samma
prompt/referensbild deterministiskt medan andra requests går igenom är det
filtret, inte nätverket.** Kända triggers: barnrelaterade ord i prompten
("children's room", "child's bed", "doll-house") och referensfoton med
barnrumsinnehåll. Formulera om ("this room", "house-shaped bed") eller byt
referensbild i stället för att felsöka infrastrukturen.

## OpenAI-modellerna (gpt-image-2.6-sunburst / -flare)
Samma parametrar som gpt-image-2 — bytet är bara modellnamnet. Samma tokenpris för
Sunburst och Flare; Flare är snabbare.
- **size**: godtycklig — kanter i multiplar av 16, max 3840px, ratio max 3:1.
  Vanliga: `1024x1536` (2:3), `1280x960` (4:3), `1024x1024`, `1280x720` (16:9).
- **quality**: `low` / `medium` / `high` / `auto`
- **background**: `opaque` / `transparent` · **output_format**: `png` / `jpeg` / `webp`

## Tips
- Lägg text på slides i PowerPoint, inte i bilden — genererad text blir ofta förvrängd.
- Ska flera bilder föreställa samma karaktär? Skriv "same character and style as ..."
  i prompten.

## Tester

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Testerna kör Replicate- och fal-backenden och servern mot lokala mockar — inga
riktiga anrop, inga kostnader.
