"""What a log line may say of an error that somebody else worded (RUN-R2).

A provider that refuses a request may quote it ("Invalid content: 'my test is
positive' is not allowed"), and so may a library's exception. Such text was
logged as it came, so a tenant's prompt could stand in the log, although
prompt text on a trace needs the tenant's name in trace_content_tenants.

The same choice now holds here. For a tenant that made it, the text is logged.
For everybody else, only words that stand in _WORDS are: the words in which
APIs and stores say what is wrong. What is in quotes goes too, unless it is
one name made of such words ('max_tokens'), and so does every number. The rest
becomes "…". So the log holds no word that the code does not hold already, and
an operator still reads "your credit balance is too low" or "maximum context
length", beside the status, code and type. Looking for the request inside the
text would not do: a provider may cut, escape or translate what it quotes.

Two things follow. A caller can have words of the list written, never others.
And a reason worded in none of them reads as "…": its code and type are left,
and the tenant can be named in trace_content_tenants while one looks for it.

The rule of a line (without_foreign_text), wherever the text stands in its
record, during a request and outside one:

  * An exception, in the message, its arguments, the fields or the traceback,
    says what told() lets it. The gateway's own exceptions are written whole,
    but for what they took over from an error they were raised for. One whose
    words are somebody else's altogether says so: foreign_text = True.
  * What the gateway's code writes itself is written as it is: a message, a
    name, a number. So it hands the exception to the logger, never its text
    (tests/observability/test_foreign_text_is_told.py reads the code for it).
  * Of a library's line only known words are left; one that was given its
    values as arguments keeps its own words and the numbers among them.
    uvicorn's lines, which are about the process, are kept.
"""
import logging
import re
import sys
import traceback
from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from enum import Enum
from pathlib import PurePath
from uuid import UUID

from app.core.config import settings
from app.core.foreign_text import shortened

GAP = "…"
_MOST_READ = 4000  # of a text that may be the whole request
_MOST_SAID = 300

_WORDS = frozenset("""
a about above accept accepted accepts access account active add additional admin after again against all allow allowed
already also alternate an and another answer anthropic any api apply are argument arguments array as assistant at
attempt attempted attempts attribute authentication authorization auto available average back bad balance base base64
batch be bearer because been before beginning below beta between bias billing block blocks body boolean both break
breakpoint broken budget busy but by bytes ca cache cached call callback calls can cancel cannot capacity cause caused
certificate change changed channel character characters charset chat check choice choices choose claude client close
closed closing cluster code codes column command completion completions concurrent config configured conflict connect
connection connections constraint contact contain contains content context control conversation convert correct corrupt
could count cpu create created credential credentials credit credits current currently data database day decode
decrease default delta denied deprecated description details developer dictionary different disabled disconnected do
document documentation documents does due duplicate during each effort either embedding embeddings empty enable enabled
encoding encountered end ended endpoint enforced engine enough entered enum error errors event exceed exceeded exceeds
exception exist existing exists exit expected expired export exporting extra failed failure false feature few field
fields file files final find finish first following for forbidden format found frequency from full function functions
future gateway gif go greater groq group had has have header headers high higher host however html http https id
identical ids if ignored image images immediately in inactive include included incorrect index inference inner input
inputs instead insufficient integer internal into invalid ip is issue it items iteration its jpeg json k kb key keys
kind known large larger last later least length less level like limit limited limits list load loading local lock log
logit logprobs long longer lookup loop lost low lower malformed match max maximal maximum maxmemory may mb memory
message messages metadata method middle mime min minimum minute missing mode model models modify monthly more most
multiple must n name names need needed network never new next no node none nonetype not null number object of off on
once one only oom open openai operand operation option options or order organization other out outbox output over
overloaded own p page parallel param parameter parameters parse part partial parts password path pdf peer penalty per
perform permission permissions permitted persist plain plan please png pool positional possible postgres prefix
presence present previous private progress project prompt properties property protocol provide provided provider quota
range rate raw reached read readonly reason reasoning receive received redis reduce refused region relation remote
remove replica request requested requests require required requires reset resource response responses result resulted
results retrieved retry retrying return returned role roles route row rows rpm run running s safe same schema scope
script second seconds see seed self send sending sent server service session set settings shorter should size slot
small so some source space span specified spend sse ssl standard start state status stop store stream streaming strict
string strings structured style subscription such supported supports syntax system table take task temperature
temporarily terminated text than that the their them then there these they thinking this those tier time timed timeout
tls to token tokens too tool tools top total tpm traces transient true try turn two type types unable unauthorized
unavailable undefined understand unexpected unique unknown unprocessable unreachable unrecognized unsupported until up
upgrade upstream uri url usage use used user username uses using utf valid validation value values verify version via
violates vllm wait was webp were when where which while will window with within without wo words write written wrong
you your
""".split())
_NAME = r"[^\W\d_]+(?:[_'’-][^\W\d_]+)*"
_TOKEN = re.compile(rf"{_NAME}|[.,:;]|[^\s\w.,:;]+|[\d_]+")
_QUOTED = re.compile(r"""(?<!\w)(?:'(?P<a>.*?)'(?!\w)|"(?P<b>.*?)"|`(?P<c>.*?)`|[‘“«](?P<d>.*?)[’”»]|['"`‘“«].*)""",
                     re.DOTALL)
# What a provider calls its reason: one short name, never a sentence.
_REASON = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}", re.IGNORECASE)


def may_quote(principal) -> bool:
    """True when this caller's tenant opted in to prompt and answer text on its traces, and so in the log.

    Off unless the deployer names the tenant (or "*") in
    trace_content_tenants: message text holds the tenant's customers' data,
    and the trace store and the log are shared by every tenant.
    """
    opted_in = {name.strip() for name in settings.trace_content_tenants.split(",") if name.strip()}
    tenant = getattr(principal, "tenant", None)
    return "*" in opted_in or (tenant is not None and tenant in opted_in)


def known_words(text: str) -> str:
    """`text` with everything but the words of _WORDS left out, each gap as one "…"."""
    text = _QUOTED.sub(_unquoted, text[:_MOST_READ])
    said: list[str] = []
    for token in _TOKEN.findall(text):
        if token in ".,:;":
            if said and said[-1] != GAP and said[-1][-1] not in ".,:;":
                said[-1] += token
        elif _is_known(token):
            said.append(token.lower())
        elif not said or said[-1] != GAP:
            said.append(GAP)
    return shortened(" ".join(said), _MOST_SAID)


def _is_known(name: str) -> bool:
    return all(part in _WORDS for part in re.split(r"[_'’-]", name.lower().replace("n't", "").replace("n’t", "")))


def _unquoted(quoted: re.Match) -> str:
    inside = next((part for part in quoted.groupdict().values() if part is not None), "")
    return f" {inside} " if re.fullmatch(_NAME, inside) else " \0 "  # known_words() asks if it knows the name


def reason(value: str | None) -> str | None:
    """A provider's code or type, when it is a name and no sentence."""
    return value if value is None or _REASON.fullmatch(value) else GAP


def place(param: str | None) -> str | None:
    """Where in the request a provider says the fault is: the wire format's names and the indexes, not a caller's keys."""
    if param is None or not re.fullmatch(r"[\w\[\].-]{1,200}", param):
        return param and GAP
    return re.sub(rf"{_NAME}|\d{{5,}}", lambda part: part[0] if _is_known(part[0]) else GAP, param)


def told(error: BaseException, principal=None) -> str:
    """What a line written for `principal`'s request says of `error`: its own text, or the known words of it."""
    text = str(error)
    if may_quote(principal):
        return text
    if _is_foreign(error):
        return _known_words_of(error)
    for earlier in _raised_for(error):
        if _is_foreign(earlier):
            for theirs in filter(None, (repr(earlier), str(earlier))):
                text = re.sub(rf"(?<!\w){re.escape(theirs)}(?!\w)", _known_words_of(earlier), text)
    return text


def told_apart(error: BaseException) -> str:
    """One line for a failure of a library that runs tasks: each innermost error's type and told(), and the system's
    error it came from. The group around them says only how many there are."""
    return "; ".join(dict.fromkeys(_named(inner) for inner in _innermost(error)))


def _innermost(error: BaseException) -> list[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        return [inner for one in error.exceptions for inner in _innermost(one)]
    return [error]


def _named(error: BaseException) -> str:
    said = f"{type(error).__name__}: {told(error)}".removesuffix(": ")
    if isinstance(error, OSError) and error.errno is not None:  # it is the system's own
        return said
    systems = [earlier for earlier in _raised_for(error) if isinstance(earlier, OSError) and earlier.errno is not None]
    return f"{said} ({type(systems[-1]).__name__}: {told(systems[-1])})" if systems else said


def _known_words_of(error: BaseException) -> str:
    sqlstate = getattr(error, "sqlstate", None)
    return known_words(str(error)) + (f" (SQLSTATE {sqlstate})" if sqlstate else "")


def _is_foreign(error: BaseException) -> bool:
    """Any text but the operating system's, the gateway's own, and a store's about itself."""
    if hasattr(error, "provider_text"):  # a ProviderError: see said_by_provider
        return said_by_provider(error)
    if type(error).__module__.partition(".")[0] == "app":
        return getattr(error, "foreign_text", False)
    if isinstance(error, OSError):  # without a number it is somebody's own words in a built-in class
        return error.errno is None
    sqlstate = getattr(error, "sqlstate", None)
    if sqlstate:  # 22: a value it cannot take; 23: a constraint, with the row; P0: raised by a function
        return sqlstate[:2] in ("22", "23", "P0")
    import redis
    return not isinstance(error, (redis.ConnectionError, redis.TimeoutError))


def _raised_for(error: BaseException) -> list[BaseException]:
    """The errors `error` was raised for, the nearest first: Python keeps them, with `from None` too."""
    found: list[BaseException] = []
    waiting = [error]
    while waiting:
        last = waiting.pop(0)
        for earlier in (last.__cause__, last.__context__, *getattr(last, "exceptions", ())):
            if earlier is not None and earlier not in found:
                found.append(earlier)
                waiting.append(earlier)
    return found


def said_by_provider(error) -> bool:
    """A ProviderError whose words quote or may quote: the provider's own, and the gateway's about a field's value."""
    from app.adapters.errors import FailureKind
    return error.provider_text or error.kind in (FailureKind.CALLER, FailureKind.UNSUPPORTED)


def provider_said(error, principal=None) -> str:
    """A ProviderError's message, as told() gives an exception's."""
    if may_quote(principal) or not said_by_provider(error):
        return error.message or ""
    return known_words(error.message or "")


# The loggers whose lines are written by this code, or say only how the process is (uvicorn's).
_OWN_LOGGERS = ("inferroute", "app", "uvicorn")
_PLAIN = (str, int, float, Decimal, date, Enum, PurePath, UUID, type(None))  # what the gateway names and counts with
_TRACEBACK = "Traceback (most recent call last):\n"


def without_foreign_text(record: logging.LogRecord, principal, fields: str) -> logging.LogRecord:
    """A copy of `record` that says only what the rule above lets it. `fields`: the attribute with the line's fields."""
    if may_quote(principal):
        return record
    own = record.name.partition(".")[0] in _OWN_LOGGERS
    message, args = record.msg, record.args
    if own and isinstance(message, str) and message.startswith(_TRACEBACK):
        # The text of a start or stop that failed, which uvicorn is handed while the error is being handled.
        failed = sys.exception()
        message = "".join(_traceback(failed, set())).rstrip() if failed else known_words(message)
    elif not isinstance(message, str) or not (own or args):
        message = _fit(message, own)
    error = record.exc_info[1] if record.exc_info else None
    return logging.makeLogRecord({
        **record.__dict__, "msg": message,
        # logging unwraps a mapping that is the only argument: its keys are the message's names, or are written with it.
        "args": ({name: _fit(arg, own) for name, arg in args.items()}
                 if isinstance(args, Mapping) and "%(" in str(message) else _fit(args, own)),
        "exc_text": "".join(_traceback(error, set())).rstrip() if error else None,
        fields: _fit(getattr(record, fields, None), own=True)})


def _fit(value, own: bool):
    """`value` as a line may hold it. `own`: the gateway's code chose it, so only exceptions and unknown objects are cut."""
    if isinstance(value, BaseException):
        return told(value)
    if isinstance(value, Mapping):
        return {_fit(key, own): _fit(inner, own) for key, inner in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        inside = [_fit(inner, own) for inner in value]
        return inside if isinstance(value, list) else tuple(inside)
    chosen = isinstance(value, _PLAIN) or type(value).__module__.partition(".")[0] == "app"
    return value if chosen and own or isinstance(value, (int, float, type(None))) else known_words(str(value))


def _traceback(error: BaseException, seen: set[int]) -> list[str]:
    """traceback.format_exception(), with told(error) for each error's own text."""
    seen.add(id(error))
    lines: list[str] = []
    before, link = error.__cause__, "The above exception was the direct cause of the following exception"
    if before is None and not error.__suppress_context__:
        before, link = error.__context__, "During handling of the above exception, another exception occurred"
    if before is not None and id(before) not in seen:
        lines += [*_traceback(before, seen), f"\n{link}:\n\n"]
    if error.__traceback__ is not None:
        lines += [_TRACEBACK, *traceback.format_tb(error.__traceback__)]
    kind = type(error)
    name = kind.__qualname__ if kind.__module__ in ("builtins", "__main__") else f"{kind.__module__}.{kind.__qualname__}"
    lines.append(f"{name}: {told(error)}\n")
    if isinstance(error, BaseExceptionGroup):
        for number, inner in enumerate(error.exceptions, 1):
            if id(inner) not in seen:
                lines += [f"\nException {number} of {name}:\n", *_traceback(inner, seen)]
    return lines
