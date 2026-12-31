"""How one request may use the response caches: its Cache-Control header, and its tenant's plan.

  Cache-Control: no-store   no cached reply, no sharing of an in-flight call, nothing written
  Cache-Control: no-cache   a fresh upstream answer (which may then be cached)

An agent that needs a fresh answer for every turn (or that must not leave
its prompts in a shared cache) sends no-store. Without the header, a repeated
request gets the first one's answer at any temperature.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class CachePolicy:
    read: bool = True  # serve a cached reply, or share an identical in-flight call
    write: bool = True  # store this reply for later requests
    # Answer from, and store for, questions that are only similar. Off unless
    # the tenant's plan asks for it: a similar question can have another answer.
    semantic: bool = False

    @classmethod
    def from_header(cls, value: str | None, *, semantic: bool = False) -> "CachePolicy":
        directives = {part.strip().lower() for part in (value or "").split(",")}
        if "no-store" in directives:
            return NOTHING_CACHED
        if "no-cache" in directives:
            return cls(read=False, write=True, semantic=semantic)
        return cls(semantic=semantic)


NOTHING_CACHED = CachePolicy(read=False, write=False)
