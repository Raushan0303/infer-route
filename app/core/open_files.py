"""How many files this process may have open, and what to make of an error when it has them all (RUN6-1, RUN6-3).

A connection is an open file. Each call in flight has two, its caller's and
its provider's, and a caller's idle one counts too. The operating system's
limit was never looked at: 512 calls in flight need more than the 1,024 a
systemd service or a login shell starts with, so there the gateway shed
callers under its own limit, charged the breakers of healthy providers with
connections it could not open, and lost usage rows it could not keep.

A process may raise the soft limit to the hard one by itself (begin()). When
it runs out all the same:

  * New calls are refused with a 503 that says nothing was sent
    (room_for_a_call()). For that the process must still take connections in,
    and one it has no file for is closed by the event loop without a word: so
    RESERVE files are kept open for nothing, and given up then. They serve the
    health checks and the scrape as well.
  * A call already in finds no connection to its provider. No provider and no
    Redis has failed, and out_of_files() tells such an error from theirs.
"""
from __future__ import annotations

import asyncio
import errno
import logging
import os
import resource
import socket
import sys
import time

from app.core.config import Settings

logger = logging.getLogger("inferroute")

# What the limit is raised to where the settings need less: idle connections come on top of the calls, 5 KB of memory
# each. Not as high as it goes: a hard limit may be a billion, and a leak should show before the memory is gone.
WANTED = 16_384
# Of the process's own: its log, journals and databases of time zones, a scrape, the outbox and its claims, the schema
# workers' pipes, tool servers, the tracing backend.
OTHER_FILES = 100
REDIS_POOLS = 3  # the limits', the caches', the classifier's: app/main.py
NO_FILE = (errno.EMFILE, errno.ENFILE)  # for this process, on the machine
RESERVE = 64  # kept back, and of a small limit a thirty-second part: less than what the page at 95% waits for

# A name that cannot be looked up is all that is left of the error when the lookup had no file to open. It needs up to
# this many at once, so with fewer to be had, that is what it was.
LOOKUP_FILES = 4
JUST_NOW_S = 5.0  # as long as this after a shortage too: the files came free since, and the lookup had failed by then
LOOK_EVERY_S = 1.0
TRY_AGAIN_S = 0.1  # how often a process short of files looks whether the shortage is over
SAID_EVERY_S = 60.0

_kept_back: list[int] = []
_short = False  # no file was left, and the ones kept back were given up
_seen_at = _said_at = _tried_at = float("-inf")  # time.monotonic()


def files_needed(config: Settings) -> int:
    return (2 * config.gateway_max_in_flight + REDIS_POOLS * config.redis_max_connections
            + config.postgres_pool_max_size + OTHER_FILES + RESERVE)


def begin(config: Settings) -> None:
    """At the start: the limit as high as it is needed, and files kept back."""
    raise_limit(config)
    _keep_back()


def _limits() -> tuple[int, int]:
    """The soft and the hard limit. No limit is -1 on Linux, and larger than any other number on macOS."""
    soft, hard = (sys.maxsize if limit == resource.RLIM_INFINITY else limit
                  for limit in resource.getrlimit(resource.RLIMIT_NOFILE))
    return soft, hard


def raise_limit(config: Settings) -> None:
    """Raise the soft limit to what the settings can need and WANTED, as far as the hard one lets it; never lower it.
    Say so when that is too few."""
    soft, hard = _limits()
    needed = files_needed(config)
    # The second when the first is refused: macOS takes no more than kern.maxfilesperproc, whatever the hard limit says.
    for wanted in (min(hard, max(needed, WANTED)), min(hard, needed)):
        if soft >= wanted:
            break
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
        except (OSError, ValueError):
            continue
        logger.info("Raised the limit on open files from %d to %d", soft, wanted)
        soft = wanted
        break
    if soft < needed:
        logger.warning(
            "This process may have %d files open, and with these settings it can need %d: 2 for each of %d calls in "
            "flight (INFERROUTE_GATEWAY_MAX_IN_FLIGHT), %d pools of %d connections to Redis "
            "(INFERROUTE_REDIS_MAX_CONNECTIONS), %d to Postgres (INFERROUTE_POSTGRES_POOL_MAX_SIZE) and %d others. Past "
            "the limit it closes new connections without an answer. Raise the hard limit (ulimits in compose, docker "
            "run --ulimit nofile=%d, LimitNOFILE in systemd), or let in fewer calls (OPERATIONS.md, \"Sizing\")",
            soft, needed, config.gateway_max_in_flight, REDIS_POOLS, config.redis_max_connections,
            config.postgres_pool_max_size, OTHER_FILES + RESERVE, max(needed, WANTED))


def _reserve() -> int:
    return min(RESERVE, _limits()[0] // 32)


def _keep_back() -> None:
    global _short, _said_at
    try:
        while len(_kept_back) < _reserve():
            _kept_back.append(os.open(os.devnull, os.O_RDONLY))
    except OSError as e:
        if e.errno in NO_FILE:
            _note(e)
    else:
        _short, _said_at = False, float("-inf")  # the next shortage is a new one, and the log says so


def room_for_a_call() -> bool:
    """Whether a new call may come in. In a shortage it may only while half of what was kept back is still free, for the
    others to be answered with. The shortage is over once there are twice as many: with fewer the next call would begin it
    again."""
    global _tried_at
    if not _short:
        return not fewer_left_than(1)
    if fewer_left_than(_reserve() // 2):
        return False
    now = time.monotonic()
    if now - _tried_at >= TRY_AGAIN_S:
        _tried_at = now
        if _can_open(2 * _reserve()):
            _keep_back()
            if not _short:
                logger.warning("There are files to open again")
    return True


def out_of_files(error: BaseException) -> bool:
    """Whether `error` came of there being no file left to open: for this process (EMFILE), or on the machine (ENFILE).

    An error of the connection's own says so somewhere in what it was raised
    for. One of the lookup of a name does not: getaddrinfo reports a name it
    does not know.
    """
    lookup = False
    waiting: list[BaseException | None] = [error]
    met: set[int] = set()
    while waiting:
        one = waiting.pop()
        if one is None or id(one) in met:
            continue
        met.add(id(one))
        if isinstance(one, socket.gaierror):  # an OSError too, with numbers of its own
            lookup = True
        elif isinstance(one, OSError) and one.errno in NO_FILE:
            _note(one)
            return True
        waiting += [one.__cause__, one.__context__, *getattr(one, "exceptions", ())]
    if not lookup:
        return False
    return fewer_left_than(LOOKUP_FILES) or time.monotonic() - _seen_at < JUST_NOW_S


def fewer_left_than(files: int) -> bool:
    """Whether fewer than `files` more can be opened now, beside those kept back: a shortage."""
    try:
        _open_and_close(files)
    except OSError as e:
        if e.errno not in NO_FILE:  # a container without /dev/null, say
            return False
        _note(e)
        return True
    return False


def _can_open(files: int) -> bool:
    try:
        _open_and_close(files)
    except OSError:
        return False
    return True


def _open_and_close(files: int) -> None:
    opened: list[int] = []
    try:
        for _ in range(files):
            opened.append(os.open(os.devnull, os.O_RDONLY))
    finally:
        for file in opened:
            os.close(file)


async def watch() -> None:
    """Look every LOOK_EVERY_S: with no file left for a caller's connection, no call comes in to find out."""
    while True:
        await asyncio.sleep(LOOK_EVERY_S)
        room_for_a_call()


def _note(error: OSError) -> None:
    """No file could be opened. On any thread."""
    global _seen_at, _said_at, _short
    _short = True
    while _kept_back:
        try:
            file = _kept_back.pop()  # one thread gets each: a file closed twice may be somebody else's by then
        except IndexError:
            break
        os.close(file)
    _seen_at = now = time.monotonic()
    if now - _said_at < SAID_EVERY_S:
        return
    _said_at = now
    logger.error("No file left to open (%s; this process may have %d): new calls get a 503 gateway_overloaded, and past "
                 "that connections are closed without an answer (OPERATIONS.md, \"InferRouteOpenFilesHigh\")",
                 errno.errorcode.get(error.errno or 0, "?"), _limits()[0])
