# imggen

Generera bilder med OpenAI:s bildmodell **`gpt-image-2`** ("Image 2"), med en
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
```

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
    input_fidelity="high",  # bevara mer detalj från referenserna
    out_path="out/rum-ny.png",
)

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
| `input_fidelity` | `None` | `high` = bevara mer detalj från referensbilderna (bara med `refs`) |
| `style` | `None` | gemensam stilrad, klistras in före prompten |
| `size` | `1024x1536` | godtycklig, kanter i multiplar av 16 (t.ex. `1280x960`, `1024x1024`) |
| `quality` | `high` | `low` / `medium` / `high` / `auto` |
| `background` | `opaque` | `opaque` / `transparent` |
| `output_format` | `png` | `png` / `jpeg` / `webp` |
| `out_path` | `None` | om satt: skriv fil och returnera `Path`, annars returnera `bytes` |
| `api_key` | `None` | annars miljövariabel / `.env` |

`generate_batch(orders, ...)` tar en lista av dicts (`id` + `prompt` + valfria fält),
kör dem parallellt och returnerar `BatchResult`-objekt (`.id`, `.path`, `.error`, `.ok`).
Varje order kan ha `styleOverride` för att avvika från den gemensamma stilen.

## Använd som CLI

```bash
# En bild direkt
imggen --prompt "a calm clay fox reading a report" --id fox --style "$CLAY"

# Med referensbilder som grund (upprepa --ref för flera)
imggen --prompt "Furnish this room in Scandinavian style" \
  --ref rum.jpg --ref stilreferens.png --input-fidelity high --id rum-ny

# En hel kö från en fil (se prompts.json)
imggen --file prompts.json                 # alla som saknas i out/
imggen --file prompts.json --force id1 id2  # tvinga om, bara vissa id
imggen --file prompts.json -c 6             # 6 parallella i stället för 10
```

### `prompts.json`-format
```json
{
  "sharedStyle": "... gemensam stilrad ...",
  "defaults": { "size": "1024x1536", "quality": "high", "output_format": "png" },
  "images": [
    { "id": "min-bild", "prompt": "engelsk motivbeskrivning", "size": "1024x1536" },
    { "id": "med-referens", "prompt": "furnish this room ...",
      "refs": ["rum.jpg"], "input_fidelity": "high" }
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

- `GET /healthz` → `{"ok": true, ...}`
- `POST /generate` med JSON: `prompt` (krävs), `style`, `size`, `quality`,
  `background`, `output_format`, `input_fidelity`, `refs`
  (lista av `{"b64": "<base64>", "name": "rum.jpg"}` eller rena base64-strängar)
  och `response` (`image` = råa bildbytes, default; `json` = `{"b64", "output_format"}`).

Servern har ingen egen auth — kör den bara på localhost eller bakom ett privat
nät (t.ex. Tailscale), aldrig öppet mot internet.

### Felsemantik

Fel returneras som JSON `{"error", "upstream_status"?, "hint"?}`:

- **400** — fel i din request (saknad prompt, ogiltig base64 …).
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

## Bildmodellen (gpt-image-2)
- **size**: godtycklig — kanter i multiplar av 16, max 3840px, ratio max 3:1.
  Vanliga: `1024x1536` (2:3), `1280x960` (4:3), `1024x1024`, `1280x720` (16:9).
- **quality**: `low` / `medium` / `high` / `auto`
- **background**: `opaque` / `transparent` · **output_format**: `png` / `jpeg` / `webp`

## Tips
- Lägg text på slides i PowerPoint, inte i bilden — genererad text blir ofta förvrängd.
- Ska flera bilder föreställa samma karaktär? Skriv "same character and style as ..."
  i prompten.
