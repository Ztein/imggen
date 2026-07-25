"""imggen — generera bilder med OpenAI:s gpt-image-2, med en gemensam stil.

Exempel:

    from imggen import generate, generate_batch

    # En bild, som bytes:
    data = generate("a calm clay fox reading a report", style=CLAY_STYLE)

    # En bild, sparad till fil:
    generate("...", style=CLAY_STYLE, out_path="out/fox.png")

    # Med referensbilder som grund (edits-endpointen):
    generate("furnish this room ...", refs=["rum.jpg"], input_fidelity="high")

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
    generate_batch,
    load_orders_file,
    resolve_api_key,
    DEFAULT_MODEL,
    DEFAULT_SIZE,
)

__all__ = [
    "generate",
    "generate_batch",
    "load_orders_file",
    "resolve_api_key",
    "BatchResult",
    "ImageGenError",
    "DEFAULT_MODEL",
    "DEFAULT_SIZE",
]

__version__ = "0.2.0"
