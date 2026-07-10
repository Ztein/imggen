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
    { "id": "min-bild", "prompt": "engelsk motivbeskrivning", "size": "1024x1536" }
  ]
}
```

Den medföljande [`prompts.json`](prompts.json) innehåller ett färdigt exempel
(clay-stil + en uppsättning motiv).

## Bildmodellen (gpt-image-2)
- **size**: godtycklig — kanter i multiplar av 16, max 3840px, ratio max 3:1.
  Vanliga: `1024x1536` (2:3), `1280x960` (4:3), `1024x1024`, `1280x720` (16:9).
- **quality**: `low` / `medium` / `high` / `auto`
- **background**: `opaque` / `transparent` · **output_format**: `png` / `jpeg` / `webp`

## Tips
- Lägg text på slides i PowerPoint, inte i bilden — genererad text blir ofta förvrängd.
- Ska flera bilder föreställa samma karaktär? Skriv "same character and style as ..."
  i prompten.
