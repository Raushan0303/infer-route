"""Lines of a server-sent event stream, split where the standard says and nowhere else (WIRE-P4).

An SSE line ends with \\r\\n, \\n or \\r. httpx's aiter_lines() follows
str.splitlines(), which also ends a line at U+2028, U+0085 and a few more.
JSON may carry those unescaped inside a string, so a model that wrote one had
its chunk cut in two, and the stream failed as unreadable after part of the
reply had been sent.
"""
import re
from collections.abc import AsyncIterator

_LINE_END = re.compile(rb"\r\n|\n|\r")


async def sse_lines(chunks: AsyncIterator[bytes]) -> AsyncIterator[str]:
    """The stream's lines, without their ends. Text after the last line end is a line too.

    Split as bytes: \\r and \\n are never part of a longer UTF-8 character,
    so a line is decoded whole even when a character is cut by a chunk.
    """
    unfinished: list[bytes] = []
    after_cr = False  # the last chunk ended with \r, which may be the first half of a \r\n
    async for chunk in chunks:
        if not chunk:
            continue
        if after_cr:
            chunk = chunk.removeprefix(b"\n")
        after_cr = chunk.endswith(b"\r")
        *ended, rest = _LINE_END.split(chunk)
        for line in ended:
            yield b"".join((*unfinished, line)).decode("utf-8", errors="replace")
            unfinished.clear()
        if rest:
            unfinished.append(rest)
    if unfinished:
        yield b"".join(unfinished).decode("utf-8", errors="replace")
