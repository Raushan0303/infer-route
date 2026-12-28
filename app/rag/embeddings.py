import asyncio
import json
import logging
import math
import re
import secrets
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from app.adapters.errors import ProviderError, ProviderUnreachable
from app.adapters.exchange import Refusal, compression_cut_short, error_status_decides
from app.adapters.openai import status_error
from app.adapters.token_counts import token_count
from app.core.config import settings
from app.gateway.models import InferRouteResponse, InferRouteUsage
from app.resilience.billable_attempts import report_cancelled_attempt

logger = logging.getLogger("inferroute")

# The provider behind every embedding: its usage rows and errors name it.
_PROVIDER = "openai"

# 2,048 vectors of 3,072 numbers are a reply of 77 MiB: read, checked and written at once they held the event loop,
# and every other tenant's calls, for 5 s (SEC-R1). So this many vectors at a time, with the loop let go in between.
VECTORS_PER_STEP = 16
# What a call holds in memory for each number of its vectors: 4 bytes, and what is around them. And for each vector,
# however short: the array, its place in the lists, and the JSON around it (up to 660). Its reply is never held whole,
# nor is the client's: kept as text and as Python floats, 2,048 long vectors took 300 MiB (SHARE-N2).
HELD_BYTES_PER_NUMBER = 5
HELD_BYTES_PER_VECTOR = 768
# A vector in the reply. No text can hold one: the quotes in a text are escaped.
_VECTOR = re.compile(rb'"embedding"\s*:\s*(\[[-+.0-9eE,\s]*\])')


def held_bytes(vectors: int, numbers: int) -> int:
    """What a call that asks for so many `vectors`, of so many `numbers` each, holds in memory."""
    return vectors * (HELD_BYTES_PER_VECTOR + numbers * HELD_BYTES_PER_NUMBER)


@dataclass(frozen=True)
class EmbeddingCall:
    """One call to the embeddings API on the gateway's own key: the provider bills it."""
    tokens: int | None  # what it billed; None when the provider did not say


class RAGEmbeddingService:

    def __init__(self, base_url: str = "https://api.openai.com/v1", api_key: str = "", *,
                 transport: httpx.AsyncBaseTransport | None = None):
        self._base_url = base_url
        self._api_key = api_key
        self._model = settings.rag_embedding_model
        self._dim = settings.rag_embedding_dim
        self._transport = transport  # None: the network; a test passes httpx.MockTransport
        self._client = None

    def _get_client(self):
        if self._client is None:
            self._client = error_status_decides(httpx.AsyncClient(
                base_url=self._base_url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=httpx.Timeout(connect=5.0, read=30.0, write=5.0, pool=5.0),
                # One for every call in flight, whose limits keep any one tenant from having them all: of httpx's
                # own 100 a tenant with a large plan could, and the others' calls waited 5 s for a 504.
                limits=httpx.Limits(max_connections=settings.gateway_max_in_flight, max_keepalive_connections=20),
                transport=self._transport,
            ))
        return self._client

    async def embed(self, text: str) -> list[float]:
        client = self._get_client()
        resp = await client.post(
            "/embeddings",
            json={"input": text, "model": self._model},
        )
        resp.raise_for_status()
        data = resp.json()
        return data["data"][0]["embedding"]

    async def embed_batch(self, texts: list[str]) -> list[array]:
        embeddings, _ = await self.embed_with_usage(texts)
        return embeddings

    @property
    def model(self) -> str:
        return self._model

    async def embed_with_usage(self, texts: Sequence[str | list[int]], *, model: str | None = None, dimensions: int | None = None,
                               user: str | None = None) -> tuple[list[array], int | None]:
        """The embeddings, in input order, as float32 (which they are made of), and the tokens the provider billed
        (None when it does not say).

        Each of `texts` is a text, or its token ids (/v1/embeddings takes both).
        `model` defaults to the RAG model: RAG's stored vectors are all of it.
        A failure is a ProviderError, so the caller gets the status it stands
        for: a 429 with its Retry-After, the caller's own 400, a 502 for an outage.

        A call cancelled while it waits (a RAG upsert's write deadline, a shutdown) is reported as one that got no
        answer, as an adapter reports a chat call: the provider may run it, and bill it. Not once an error status
        is in. One still connecting counts too: a rare one, charged at its small bound, never a paid call given away.
        """
        body: dict = {"input": list(texts), "model": model or self._model}
        if dimensions is not None:
            body["dimensions"] = dimensions
        if user is not None:
            body["user"] = user
        answer = Refusal()
        try:
            data = await self._post_embeddings(body, answer)
            tokens = _billed_tokens(data)
            embeddings = await _vectors(data, len(texts))
        except asyncio.CancelledError:
            if not answer.refused:
                report_cancelled_attempt(_PROVIDER, body["model"])
            raise
        if embeddings is None:
            raise _unusable(data, tokens, body["model"])
        return embeddings, tokens

    async def _post_embeddings(self, body: dict, answer: Refusal) -> dict:
        """The embeddings API's JSON reply to `body`; any failure to get one, as a ProviderError."""
        reply, readable = _Reply(), True
        try:
            async with self._get_client().stream("POST", "/embeddings", json=body, extensions=answer.extensions) as resp:
                if resp.status_code < 300:  # an error's body has been read (error_status_decides)
                    async for piece in resp.aiter_bytes():
                        try:
                            await reply.feed(piece)
                        except ValueError:
                            readable = False
                            break
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise ProviderUnreachable(_PROVIDER) from None
        except httpx.ReadTimeout:
            # The request went out and no answer came: the API may have run it, and bill it
            # (X-InferRoute-Billed: maybe, so a client does not pay twice by retrying on the status).
            raise ProviderError.no_answer(_PROVIDER, "timed out waiting for the embeddings API",
                                          model=body.get("model")) from None
        except (httpx.ReadError, httpx.RemoteProtocolError):
            raise ProviderError.no_answer(_PROVIDER, "the connection to the embeddings API dropped before it "
                                          "answered", model=body.get("model"), status=502) from None
        except httpx.DecodingError:  # a 200 with broken compression: accepted, so it may be billed
            raise _not_unpacked(body) from None
        except httpx.TimeoutException:
            raise ProviderError.unavailable(_PROVIDER, "timed out waiting for the embeddings API", status=504) from None
        except httpx.TransportError:
            raise ProviderError.unavailable(_PROVIDER, "could not reach the embeddings API") from None
        if resp.status_code >= 300:
            raise status_error(_PROVIDER, resp, self._api_key, overflow_param="input")
        try:
            data = reply.value() if readable else None
        except (ValueError, RecursionError):  # not JSON, or nested past what the stack holds
            if compression_cut_short(resp):
                raise _not_unpacked(body) from None
            data = None
        if not isinstance(data, dict):  # a 200, so the call was taken: it may be billed, as on chat
            raise ProviderError.no_answer(_PROVIDER, "unreadable reply from the embeddings API",
                                          model=body.get("model"), status=502)
        return data

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None


def _not_unpacked(body: dict) -> ProviderError:
    return ProviderError.no_answer(_PROVIDER, "the embeddings API's answer could not be unpacked",
                                   model=body.get("model"), status=502)


class _Reply:
    """The API's reply as it comes in: each vector is taken out of the text once it is whole, 4 bytes a number.

    As a large request body is read (app/gateway/body.py _loads_in_steps): a
    number nobody can guess is left in the vector's place, for parse_float to
    put the vector back.
    """

    def __init__(self) -> None:
        self._mark = f"0.{secrets.randbits(128)}"
        self._vectors: dict[str, array] = {}
        self._rest: list[bytes] = []  # the reply without them
        self._open: list[bytes] = []  # from the last entry's start on: its vector's end may be still to come

    async def feed(self, piece: bytes) -> None:
        """Raises ValueError for a vector that is not JSON."""
        self._open.append(piece)
        if b"]" not in piece:
            return
        text = b"".join(self._open)
        end = 0
        for found in _VECTOR.finditer(text):
            try:
                vector = array("f", json.loads(found[1]))
            except OverflowError:  # a whole number no float holds: it stays in the text, for _vectors to refuse
                continue
            name = f"{self._mark}e{len(self._vectors)}"
            self._vectors[name] = vector
            self._rest += [text[end:found.start(1)], name.encode()]
            end = found.end()
            if len(self._vectors) % VECTORS_PER_STEP == 0:
                await asyncio.sleep(0)
        opens_at = text.rfind(b"{", end)
        self._open = [text[opens_at:]] if opens_at >= 0 else []
        self._rest.append(text[end:opens_at] if opens_at >= 0 else text[end:])

    def value(self) -> Any:
        """The whole reply, or a ValueError when it is not JSON."""
        def vector_or_number(literal: str) -> array | float:
            vector = self._vectors.pop(literal, None)
            return float(literal) if vector is None else vector

        return json.loads(b"".join([*self._rest, *self._open]), parse_float=vector_or_number)


def _billed_tokens(data: dict) -> int | None:
    """The tokens the reply says it billed; None when it says nothing that is a count, which charges the bound.

    Never an exception: the vectors beside a broken `usage` are good, and
    paid for (GATE-SK2). Zero is none: every input has a token.
    """
    usage = data.get("usage")
    try:
        return token_count(usage.get("prompt_tokens") if isinstance(usage, dict) else None) or None
    except ValueError:
        return None


async def _vectors(data: dict, count: int) -> list[array] | None:
    """The reply's `count` vectors in input order, or None when it does not hold one for each input."""
    try:
        entries = sorted(data["data"], key=lambda entry: entry["index"])
        vectors = [entry["embedding"] for entry in entries]
    except (KeyError, TypeError):
        return None
    if [entry["index"] for entry in entries] != list(range(count)):
        return None
    for at, vector in enumerate(vectors):
        if not isinstance(vector, list | array) or not vector:
            return None
        try:
            vectors[at] = array("f", vector) if isinstance(vector, list) else vector
        except (TypeError, OverflowError):
            return None
        if not math.isfinite(sum(vectors[at])):  # one NaN or Infinity in it makes the sum one
            return None
        if at % VECTORS_PER_STEP == 0:
            await asyncio.sleep(0)
    return vectors


def _unusable(data: dict, tokens: int | None, model: str) -> ProviderError:
    """The failure for a 200 without a vector for each input.

    The provider ran the call when it says what it billed, or sent vectors at
    all: a reply to pay for once, and to say `yes` about, so that no client
    pays again without deciding to. Otherwise nothing says it ran.
    """
    if tokens is None and not data.get("data"):
        return ProviderError.unavailable(_PROVIDER, "unreadable reply from the embeddings API")
    usage = InferRouteUsage.not_reported() if tokens is None else InferRouteUsage(input_tokens=tokens, output_tokens=0)
    return ProviderError.unusable_reply(
        _PROVIDER, "its reply did not hold a usable vector for each input", code="unusable_reply",
        billed=InferRouteResponse(model=model, usage=usage, provider=_PROVIDER))
