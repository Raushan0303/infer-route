"""The price list as a person read it from each provider, kept apart from the table the gateway bills from.

app/routing/pricing.py is compared with this row by row (test_reviewed_prices.py), so a price that is
mistyped, or changed without a second look, fails a test: gpt-4.1's output price divided by ten passed the
whole suite. To change a price: read it at its source, then write the number here by hand and the day it
was read. Never copy it from pricing.py, and never compute one column from another.

USD per 1M tokens: input, output, cache read, 5-minute cache write, 1-hour cache write. None: the provider
publishes no such rate for the model.
"""
from typing import NamedTuple


class Reviewed(NamedTuple):
    input: float
    output: float
    cache_read: float | None
    cache_write: float | None
    cache_write_1h: float | None
    source: str


# The claude-api skill reference as bundled on 26 Dec 2026 (its model table is dated 10 Dec 2026), files under
# shared/. Input and output are in SKILL.md, "Current Models"; the cache rates where each row says.
_CACHE_RULE = "reads 0.1x, 5-minute writes 1.25x, 1-hour writes 2x: prompt-caching.md"
_FABLE_5_2 = "models.md, Claude Fable 5.2; read 26 Dec 2026"
_FABLE_5_1 = "model-migration.md, Migrating to Claude Fable 5.1, Pricing; read 26 Dec 2026"
_FABLE_5 = "models.md, Claude Fable 5 (cache reads at $1); read 26 Dec 2026"
_OPUS_5_5 = "model-migration.md, Migrating to Claude Opus 5.5, Pricing; read 26 Dec 2026"
_SONNET_5_5 = "model-migration.md, Migrating to Claude Sonnet 5.5; read 26 Dec 2026"
_AT_ITS_TABLE = f"SKILL.md, Current Models; {_CACHE_RULE}; read 26 Dec 2026"
# Not in that reference with a price, so not read again on 26 Dec: as pricing.py recorded them.
_CLAUDE_PAGE = f"https://platform.claude.com/docs/en/about-claude/pricing; {_CACHE_RULE}; read 25 Dec 2026"
_CLAUDE_OLD_PAGE = f"https://www.anthropic.com/pricing; {_CACHE_RULE}; read 8 Oct 2026"
# OpenAI and Groq: the pages could not be opened for this copy, so these are pricing.py's own readings.
_OPENAI_PAGE = "https://developers.openai.com/api/docs/pricing; read 25 Dec 2026"
_OPENAI_MODEL_PAGE = "https://developers.openai.com/api/docs/models/<model>; read 25 Dec 2026"
_GROQ_PAGE = "https://groq.com/pricing; read 8 Oct 2026"
_GROQ_MODELS = "https://console.groq.com/docs/models; read 25 Dec 2026"
_OPENAI_EMBEDDINGS = "the OpenAI pricing page's embeddings table, as last known; never read again"

CHAT: dict[str, Reviewed] = {
    "claude-fable-5-2": Reviewed(8.00, 40.00, 0.20, 10.00, 16.00, _FABLE_5_2),
    "claude-mythos-5-2": Reviewed(8.00, 40.00, 0.20, 10.00, 16.00, _FABLE_5_2),
    "claude-fable-5-1": Reviewed(10.00, 50.00, 0.25, 12.50, 20.00, _FABLE_5_1),
    "claude-mythos-5-1": Reviewed(10.00, 50.00, 0.25, 12.50, 20.00, _FABLE_5_1),
    "claude-fable-5": Reviewed(10.00, 50.00, 1.00, 12.50, 20.00, _FABLE_5),
    "claude-mythos-5": Reviewed(10.00, 50.00, 1.00, 12.50, 20.00, _FABLE_5),
    "claude-opus-5-6": Reviewed(4.00, 20.00, 0.20, 5.00, 8.00, _OPUS_5_5),
    "claude-opus-5-5": Reviewed(4.00, 20.00, 0.20, 5.00, 8.00, _OPUS_5_5),
    "claude-opus-5": Reviewed(5.00, 25.00, 0.50, 6.25, 10.00, _AT_ITS_TABLE),
    "claude-opus-4-8": Reviewed(5.00, 25.00, 0.50, 6.25, 10.00, _AT_ITS_TABLE),
    "claude-opus-4-7": Reviewed(5.00, 25.00, 0.50, 6.25, 10.00, _AT_ITS_TABLE),
    "claude-opus-4-6": Reviewed(5.00, 25.00, 0.50, 6.25, 10.00, _AT_ITS_TABLE),
    "claude-opus-4-5": Reviewed(5.00, 25.00, 0.50, 6.25, 10.00, _CLAUDE_PAGE),
    "claude-sonnet-5-6": Reviewed(2.00, 10.00, 0.10, 2.50, 4.00, _SONNET_5_5),
    "claude-sonnet-5-5": Reviewed(2.00, 10.00, 0.10, 2.50, 4.00, _SONNET_5_5),
    "claude-sonnet-5": Reviewed(2.00, 10.00, 0.20, 2.50, 4.00, _SONNET_5_5),
    "claude-sonnet-4-6": Reviewed(3.00, 15.00, 0.30, 3.75, 6.00, _AT_ITS_TABLE),
    "claude-sonnet-4-20250514": Reviewed(3.00, 15.00, 0.30, 3.75, 6.00, _CLAUDE_OLD_PAGE),
    "claude-haiku-5-5": Reviewed(0.10, 0.50, 0.01, 0.125, 0.20, _AT_ITS_TABLE),
    "claude-haiku-4-5": Reviewed(1.00, 5.00, 0.10, 1.25, 2.00, _AT_ITS_TABLE),
    "claude-3-5-haiku-20241022": Reviewed(0.80, 4.00, 0.08, 1.00, 1.60, _CLAUDE_OLD_PAGE),
    "gpt-4o": Reviewed(2.50, 10.00, 1.25, None, None, _OPENAI_PAGE),
    "gpt-4o-mini": Reviewed(0.15, 0.60, 0.075, None, None, _OPENAI_PAGE),
    "gpt-4.1": Reviewed(2.00, 8.00, 0.50, None, None, _OPENAI_PAGE),
    "gpt-4.1-mini": Reviewed(0.40, 1.60, 0.10, None, None, _OPENAI_PAGE),
    "gpt-5": Reviewed(1.25, 10.00, 0.125, None, None, _OPENAI_MODEL_PAGE),
    "gpt-5-mini": Reviewed(0.25, 2.00, 0.025, None, None, _OPENAI_MODEL_PAGE),
    "o1": Reviewed(15.00, 60.00, 7.50, None, None, _OPENAI_MODEL_PAGE),
    "o3": Reviewed(2.00, 8.00, 0.50, None, None, _OPENAI_MODEL_PAGE),
    "o3-mini": Reviewed(1.10, 4.40, 0.55, None, None, _OPENAI_MODEL_PAGE),
    "o4-mini": Reviewed(1.10, 4.40, 0.275, None, None, _OPENAI_MODEL_PAGE),
    "chatgpt-4o-latest": Reviewed(5.00, 15.00, None, None, None, _OPENAI_MODEL_PAGE),
    "llama-3.3-70b-versatile": Reviewed(0.59, 0.79, None, None, None, _GROQ_PAGE),
    "llama-3.1-8b-instant": Reviewed(0.05, 0.08, None, None, None, _GROQ_PAGE),
    "openai/gpt-oss-120b": Reviewed(0.33, 0.71, None, None, None, _GROQ_MODELS),
}

# Prompts longer than this many tokens are billed at the second row, whole.
LONG_CONTEXT: dict[str, tuple[int, Reviewed]] = {
    "claude-haiku-5-5": (100_000, Reviewed(
        0.50, 2.50, 0.05, 0.625, 1.00, "model-migration.md, Migrating to Claude Haiku 5.5; read 26 Dec 2026")),
}

# Every Claude row, by where the call ran. "1.1x price" for US-only inference: platform-availability.md, inference_geo.
CLAUDE_GEO = {"global": 1.0, "us": 1.1}

EMBEDDINGS: dict[str, tuple[float, str]] = {
    "text-embedding-3-small": (0.02, _OPENAI_EMBEDDINGS),
    "text-embedding-3-large": (0.13, _OPENAI_EMBEDDINGS),
    "text-embedding-ada-002": (0.10, _OPENAI_EMBEDDINGS),
}

# Dated ids, and the family each is billed as. Sources: beside SNAPSHOTS in pricing.py.
SNAPSHOTS: dict[str, str] = {
    "gpt-4o-2024-11-20": "gpt-4o",
    "gpt-4o-2024-08-06": "gpt-4o",
    "gpt-4o-mini-2024-07-18": "gpt-4o-mini",
    "gpt-4.1-2025-04-14": "gpt-4.1",
    "gpt-4.1-mini-2025-04-14": "gpt-4.1-mini",
    "gpt-5-2025-08-07": "gpt-5",
    "gpt-5-mini-2025-08-07": "gpt-5-mini",
    "o1-2024-12-17": "o1",
    "o3-2025-04-16": "o3",
    "o3-mini-2025-01-31": "o3-mini",
    "o4-mini-2025-04-16": "o4-mini",
    "claude-haiku-4-5-20251001": "claude-haiku-4-5",
    "claude-opus-4-5-20251101": "claude-opus-4-5",
}
