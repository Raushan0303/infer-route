"""Per-request cache control, read from the standard Cache-Control request header.

  Cache-Control: no-store   no cached reply, no sharing of an in-flight call, nothing written
  Cache-Control: no-cache   a fresh upstream answer (which may then be cached)

An agent that needs a fresh answer for every turn (or that must not leave
its prompts in a shared cache) sends no-store.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class CachePolicy:
    read: bool = True  # serve a cached reply, or share an identical in-flight call
    write: bool = True  # store this reply for later requests

    @classmethod
    def from_header(cls, value: str | None) -> "CachePolicy":
        directives = {part.strip().lower() for part in (value or "").split(",")}
        if "no-store" in directives:
            return cls(read=False, write=False)
        if "no-cache" in directives:
            return cls(read=False, write=True)
        return cls()
