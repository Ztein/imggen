"""imggen — generera bilder med gpt-image-2.6 (Sunburst/Flare) eller öppna modeller via Replicate/fal.ai, med en gemensam stil.

Exempel:

    from imggen import generate, generate_batch

    # En bild, som bytes:
    data = generate("a calm clay fox reading a report", style=CLAY_STYLE)

    # En bild, sparad till fil:
    generate("...", style=CLAY_STYLE, out_path="out/fox.png")

    # Med referensbilder som grund (edits-endpointen):
    generate("furnish this room ...", refs=["rum.jpg"])

    # Öppen modell via Replicate (kräver REPLICATE_API_TOKEN):
    generate("...", model="qwen-image-2.1", refs=["rum.jpg"], out_path="out/rum.png")

    # Många parallellt:
    generate_batch(
        [{"id": "fox", "prompt": "..."}, {"id": "owl", "prompt": "..."}],
        style=CLAY_STYLE,
        out_dir="out",
        concurrency=10,
    )
"""

from ._core import (
    BatchResult,
    ImageGenError,
    generate,
    generate_result,
    GenerateResult,
    generate_batch,
    load_orders_file,
    resolve_api_key,
    DEFAULT_MODEL,
    DEFAULT_SIZE,
    MODELS,
)

__all__ = [
    "generate",
    "generate_result",
    "GenerateResult",
    "generate_batch",
    "load_orders_file",
    "resolve_api_key",
    "BatchResult",
    "ImageGenError",
    "DEFAULT_MODEL",
    "DEFAULT_SIZE",
    "MODELS",
]

__version__ = "0.6.0"
