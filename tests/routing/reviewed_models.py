"""What each model takes and can do, as a person read it from each provider, kept apart from the catalog.

app/routing/model_catalog.py is compared with this row by row (test_reviewed_models.py), as the prices are
with reviewed_prices.py. The catalog decides who gets a call: "auto" sends tools, a JSON schema or an image
only to a model it says takes them, and a prompt is held at most to its context window. With every GPT model
marked as unable to use tools, all 4,370 tests of routing, the adapters, the gateway and the contract still
passed. To change a row: read it at its source, then write it here by hand. Never copy it from the catalog.

None: nobody has published it where it was looked for, and /v1/models says null.
"""
from typing import NamedTuple


class Reviewed(NamedTuple):
    context_window: int | None
    max_output_tokens: int | None
    tools: bool | None
    json_schema: bool | None
    vision: bool | None
    max_image_tokens: int | None  # the most one image can bill; None for a model that takes none
    source: str
    retired: bool = False


# The claude-api skill reference (its model table is dated 10 Dec 2026), files under shared/, read 29 Dec 2026.
_NOW = "models.md, Current Models; tool-use-concepts.md line 585; vision-coordinates.md, Tier"
_OLD = "models.md, Deprecated and Retired Models: no limits; tool-use-concepts.md line 585; vision-coordinates.md"
# OpenAI and Groq: their pages could not be opened for this copy, so these are the catalog's own readings.
_GPT_4O = "OpenAI's model docs (no limits read); guides/images-vision: 85 + 8 x 170, 2833 + 8 x 5667; 25 Dec 2026"
_OPENAI = "https://developers.openai.com/api/docs/models/<model>; read 25 Dec 2026; image figure not read, held high"
_GROQ = "Groq's docs: tool use, text only; whether it enforces a schema was not found; read 25 Dec 2026"

MODELS: dict[str, Reviewed] = {
    "claude-fable-5-2": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-mythos-5-2": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-fable-5-1": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-mythos-5-1": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-fable-5": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-mythos-5": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-opus-5-6": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-opus-5-5": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-opus-5": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-opus-4-8": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-opus-4-7": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-opus-4-6": Reviewed(1_000_000, 128_000, True, True, True, 1568, _NOW),
    "claude-sonnet-5-6": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-sonnet-5-5": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-sonnet-5": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-sonnet-4-6": Reviewed(1_000_000, 128_000, True, True, True, 1568, _NOW),
    "claude-haiku-5-5": Reviewed(1_000_000, 128_000, True, True, True, 4784, _NOW),
    "claude-haiku-4-5": Reviewed(200_000, 64_000, True, True, True, 1568, _NOW),
    "claude-opus-4-5": Reviewed(None, None, True, True, True, 1568, _OLD),
    "claude-sonnet-4-20250514": Reviewed(None, None, True, False, True, 1568, _OLD, retired=True),
    "claude-3-5-haiku-20241022": Reviewed(None, None, True, False, True, 1568, _OLD, retired=True),
    "gpt-4o": Reviewed(None, None, True, True, True, 1445, _GPT_4O),
    "gpt-4o-mini": Reviewed(None, None, True, True, True, 48_169, _GPT_4O),
    "gpt-4.1": Reviewed(1_047_576, 32_768, True, True, True, 48_169, _OPENAI),
    "gpt-4.1-mini": Reviewed(1_047_576, 32_768, True, True, True, 48_169, _OPENAI),
    "gpt-5": Reviewed(400_000, 128_000, True, True, True, 48_169, _OPENAI, retired=True),
    "gpt-5-mini": Reviewed(400_000, 128_000, True, True, True, 48_169, _OPENAI, retired=True),
    "o1": Reviewed(200_000, 100_000, True, True, True, 48_169, _OPENAI, retired=True),
    "o3": Reviewed(200_000, 100_000, True, True, True, 48_169, _OPENAI, retired=True),
    "o3-mini": Reviewed(200_000, 100_000, True, True, False, None, _OPENAI, retired=True),
    "o4-mini": Reviewed(200_000, 100_000, True, True, True, 48_169, _OPENAI, retired=True),
    "chatgpt-4o-latest": Reviewed(128_000, 16_384, None, None, True, 48_169, _OPENAI, retired=True),
    "llama-3.3-70b-versatile": Reviewed(None, None, True, None, False, None, _GROQ),
    "llama-3.1-8b-instant": Reviewed(None, None, True, None, False, None, _GROQ),
    "openai/gpt-oss-120b": Reviewed(131_072, 65_536, True, None, False, None, _GROQ),
}
