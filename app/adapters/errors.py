"""One error type for every upstream failure, classified for failover.

Adapters raise ProviderError and nothing else, so the failover chain decides
from `kind` alone:

- CALLER: the request itself is wrong (400, 404, 413, 422). Every provider
  would say the same, so the status goes back to the caller unchanged: no
  failover, and the provider's breaker is not charged with a failure.
- RATE_LIMITED: the provider is up but throttling us (429). Try the next
  provider; if every one is throttled the caller gets a 429 with Retry-After.
  As the answer to a test call neither of the two is a verdict (ROUTE-N3).
- PROVIDER: this provider failed (401/403, 5xx, timeouts, unreadable replies).
  Charge its breaker and try the next one. A 400 about the gateway's own
  account (no credit left) is one of these, read as a 402. Two failures end
  the chain instead, because the provider has billed the attempt, or may have, and
  the next provider would bill again (`billable`): a reply that arrived but
  must not be used (`billed`: it broke the requested schema), which leaves
  the breaker alone since the provider is up (`provider_answered`), and a
  request that went out and got no answer (`unanswered`: a read timeout, a
  connection dropped while the reply was awaited).
- UNSUPPORTED: this provider cannot take the request as written (a field it
  has no equivalent for), found before any call. Another provider may honour
  it, so try the next one; if none can, the caller gets that 400.
- HELD_BACK: the gateway kept the call back, and nothing was sent: no
  connection to the provider came free in time, the gateway was at its limit
  of attempts in flight, or the tenant had used its share of the provider
  account's rate limit. The provider proved nothing, so no breaker hears of
  it (PERF-01). Try the next one; if none can take it, the caller gets the
  status the error carries (503 gateway_overloaded, 429
  upstream_share_exhausted), with Retry-After.
"""
import email.utils
import math
import re
import time
from enum import StrEnum
from urllib.parse import urlsplit

from app.core.foreign_text import repeatable
from app.core.open_files import out_of_files
from app.gateway.models import InferRouteResponse

# Upstream statuses that describe the request, not the provider.
CALLER_STATUSES = frozenset({400, 404, 413, 422})

# Upstream statuses that mean the provider is too busy right now: Claude's
# 529 overloaded_error, and a 503. The caller gets a 503 with Retry-After
# (app/gateway/errors.py), which clients retry; a 529 they do not know.
OVERLOADED_STATUSES = frozenset({503, 529})

# How providers word a prompt over the model's context window, lower-cased.
# Claude gives such a 400 no error code (anthropic 2.25.0 has none for it),
# nor do OpenAI-compatible servers such as vLLM; OpenAI itself sends
# context_length_exceeded, the code OpenAI clients look for. Matching words
# is a last resort: if a provider rewords its message, the 400 still comes
# back as a 400, only without the code.
_CONTEXT_OVERFLOW_PHRASES = (
    "prompt is too long",  # Claude: the prompt alone is over the window
    "exceed context limit",  # Claude: the prompt and max_tokens together are
    "maximum context length",  # OpenAI's wording, which vLLM and others copy
)
CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"

# How a 400 begins when it is about our account with the provider, not the
# request: no credit, a spend limit, an organization switched off. Clients
# used to be told their request was invalid, nobody failed over, and nothing
# alerted (RUN-O2). Only the beginning counts: a provider may quote the
# caller's own text further on ("Invalid value: 'your credit balance...'"),
# and a caller must not be able to have its mistakes charged to the provider.
_ACCOUNT_REFUSALS = (
    "your credit balance is too low",  # Claude, no credit left
    "you have reached your specified api usage limits",  # Claude, the spend limit set in its console
    "this organization has been disabled",  # Claude
    "billing hard limit has been reached",  # OpenAI
    "your account is not active",  # OpenAI: "..., please check your billing details"
    "you exceeded your current quota",  # OpenAI: "..., please check your plan and billing details"
)

# The hosted APIs whose own words about a bad request a caller may read. Any
# other address is somebody's server, or a proxy, whose errors can name what
# is behind it.
_HOSTED_APIS = frozenset({"api.anthropic.com", "api.openai.com", "api.groq.com"})
_PASSED_ON_STATUSES = frozenset({400, 413, 422})
MAX_PASSED_ON_CHARS = 500
# What a hosted provider's text can say about the gateway's account, or a machine.
_PRIVATE = re.compile(
    r"\b(?:sk|gsk|pk|rk|sess)-[\w-]{8,}|\bgsk_\w{8,}|\bbearer\s+[^\s,;]+"  # keys
    r"|\b(?:org|proj|acct|wrkspc|workspace)[-_](?=\w*\d)\w{6,}|\b(?:org|proj)-\w{8,}"  # account ids
    r"|\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b"  # Claude's organization ids are UUIDs
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"  # email addresses
    r"|\b\d{1,3}(?:\.\d{1,3}){3}\b",  # IP addresses
    re.IGNORECASE)

# What writing a request as JSON raises: a number JSON has no form for, an unpaired surrogate (a
# UnicodeEncodeError is a ValueError), or nesting past what the stack holds.
UNWRITABLE_JSON = (ValueError, RecursionError)

# Anthropic's error types, for errors that arrive inside a 200 stream.
_ANTHROPIC_TYPE_STATUS = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "conflict_error": 409,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "timeout_error": 504,
    "overloaded_error": 529,
}

# A 429 that no amount of waiting fixes: our account's spend cap (Anthropic)
# or its credit or spend limit running out. OpenAI sends type
# "insufficient_quota" and a code naming what ran out
# (https://platform.openai.com/docs/guides/error-codes); either one is enough.
_SPEND_CAP_CODES = frozenset({
    "enforced_spend_limit_reached",
    "billing_hard_limit_reached",
    "billing_not_active",
    "insufficient_quota",
    "credit_balance_exhausted",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "api_key_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
})


class FailureKind(StrEnum):
    CALLER = "caller"
    RATE_LIMITED = "rate_limited"
    PROVIDER = "provider"
    UNSUPPORTED = "unsupported"
    HELD_BACK = "held_back"


def classify_status(status: int, error_code: str | None = None, error_type: str | None = None) -> FailureKind:
    if status in CALLER_STATUSES:
        return FailureKind.CALLER
    if status == 429:
        # A spend cap is our account's problem: fail over and let the breaker
        # stop us hammering it, rather than telling the caller to wait.
        spend_cap = error_code in _SPEND_CAP_CODES or error_type in _SPEND_CAP_CODES
        return FailureKind.PROVIDER if spend_cap else FailureKind.RATE_LIMITED
    return FailureKind.PROVIDER


def is_context_overflow(status: int, message: str) -> bool:
    """True for a provider's 400 that says the prompt does not fit the model's context window."""
    lowered = message.lower()
    return status == 400 and any(phrase in lowered for phrase in _CONTEXT_OVERFLOW_PHRASES)


def is_account_refusal(status: int, message: str, code: str | None, error_type: str | None) -> bool:
    """True for a provider's 400 that is about the gateway's account with it (credit, a spend limit)."""
    if status != 400:
        return False
    return (code in _SPEND_CAP_CODES or error_type in _SPEND_CAP_CODES or error_type == "billing_error"
            or message.strip().lower().startswith(_ACCOUNT_REFUSALS))


def is_hosted_api(url: object) -> bool:
    """True for the public API of a provider named here, over TLS: never for a self-hosted server or a proxy."""
    parts = urlsplit(str(url))
    return parts.scheme == "https" and parts.hostname in _HOSTED_APIS


def _for_the_caller(text: str) -> str:
    """A hosted provider's words about a request, on one line and without ids of the gateway's account.

    Cut before the patterns run: a provider can quote megabytes of the
    caller's own text, and their time grows faster than its length.
    """
    text = text[:4 * MAX_PASSED_ON_CHARS]
    line = " ".join(re.sub(r"[\x00-\x1f\x7f]", " ", text).split())
    line = _PRIVATE.sub("[redacted]", line)
    return line if len(line) <= MAX_PASSED_ON_CHARS else line[:MAX_PASSED_ON_CHARS] + "..."


def status_for_error_type(error_type: object, default: int = 502) -> int:
    """The HTTP status an Anthropic error type stands for (mid-stream errors arrive in a 200)."""
    return _ANTHROPIC_TYPE_STATUS.get(error_field(error_type) or "", default)


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    """Retry-After as seconds to wait: either delta-seconds or an HTTP date."""
    if not value:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):  # OverflowError: a time zone of absurd size
            return None
        if when is None:
            return None
        seconds = when.timestamp() - (time.time() if now is None else now)
    if math.isnan(seconds) or math.isinf(seconds):
        return None
    return max(0.0, seconds)


def redact(text: str, *secrets: str) -> str:
    """Remove credentials from text that is about to leave the process."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


def error_field(value: object) -> str | None:
    """The type, code or param of a provider's error object, as short text, or None when it is no name at all.

    Any server's JSON can stand here. A list as the type raised where it was
    looked up in a set, so a caller's 400 counted as the provider's failure,
    and five of them closed the provider for everybody (SK3-1).
    """
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)  # some servers send a number for a code
    return repeatable(value) if isinstance(value, str) else None


def error_words(value: object) -> str:
    """A provider's error message as text, whatever JSON stands in its place; "" when there is none."""
    if isinstance(value, str):
        return value
    try:
        return str(value) if value else ""
    except RecursionError:
        return ""


OPEN_FILES = "open_files"  # ProviderError.full of a call held back because this process can open no more of them


class ProviderError(Exception):
    """An upstream call failed.

    `message` is free of the adapter's key. When the provider wrote it
    (`provider_text`, set by from_status), the caller reads a fixed text
    instead (app/gateway/errors.py, SEC-G18) and the log holds its known words
    (app/observability/log_words.py): a provider's error can quote the request,
    and name internal hosts, org ids or other secrets.
    `caller_text` is the exception: what a hosted provider said about the
    request itself, redacted, which the caller needs to correct it (WIRE-P6).
    Every other message is the gateway's own words.
    """

    # What was full, for a call held back with gateway_overloaded: the cause inferroute_gateway_overloaded_total counts.
    full = "connection_pool"

    def __init__(
        self,
        provider_id: str,
        kind: FailureKind,
        status: int,
        message: str,
        *,
        error_type: str | None = None,
        code: str | None = None,
        param: str | None = None,
        retry_after_s: float | None = None,
        provider_answered: bool = False,
        unanswered: bool = False,
        model: str | None = None,
        billed: InferRouteResponse | None = None,
    ):
        super().__init__(f"{provider_id}: {status} {message}")
        self.provider_id = provider_id
        self.kind = kind
        self.status = status
        self.message = message
        self.error_type = error_type
        self.code = code
        self.param = param
        self.retry_after_s = retry_after_s
        # The provider is up and answered; only its answer is unusable.
        self.provider_answered = provider_answered
        # The request reached the provider and no answer came back: it may have
        # run the call and billed it, so the call's cost is unknown, not zero.
        self.unanswered = unanswered
        self.model = model  # the model the request was sent for, when the adapter says
        # A finished reply the provider billed and the caller must not get:
        # its usage, without its content (unusable_reply).
        self.billed = billed
        # A call held back for a wait that only its own tenant was told (RetryAfterBook): others' calls still go out.
        self.tenants_own_wait = False
        self.provider_text = False  # `message` is the provider's own words (from_status)
        self.caller_text: str | None = None  # those words as the caller may read them, when it may

    @property
    def billable(self) -> bool:
        """The provider has billed this attempt, or may have: an answer that must not be used, or none at all.

        FailoverChain ends at such an attempt, since the next provider would
        bill again, and the request that made it pays for it.
        """
        return self.unanswered or self.billed is not None

    @property
    def from_provider(self) -> bool:
        """The provider itself sent this: an error of its own, or a reply that cannot be used. Not a silence, nor the
        gateway's own refusal."""
        return self.provider_text or self.provider_answered

    @classmethod
    def from_status(
        cls,
        provider_id: str,
        status: int,
        message: str,
        *,
        error_type: object = None,
        code: object = None,
        param: object = None,
        retry_after_s: float | None = None,
        overflow_param: str = "messages",
        hosted: bool = False,
    ) -> "ProviderError":
        # `overflow_param` is the request field that held the text too long for
        # the model: messages on chat, input on embeddings. `hosted`: `message`
        # is what a public API (is_hosted_api) wrote in its own error object.
        # Its type, code and param are read here as they came: any JSON (error_field).
        error_type, code, param = error_field(error_type), error_field(code), error_field(param)
        if is_account_refusal(status, message, code, error_type):
            status = 402  # the status other providers give it, and every reader of this error handles
        if code is None and is_context_overflow(status, message):
            code, param = CONTEXT_LENGTH_EXCEEDED, param or overflow_param
        error = cls(provider_id, classify_status(status, code, error_type), status, message,
                    error_type=error_type, code=code, param=param, retry_after_s=retry_after_s)
        error.provider_text = True
        if hosted and error.kind == FailureKind.CALLER and status in _PASSED_ON_STATUSES:
            error.caller_text = _for_the_caller(message)
        return error

    @property
    def overloaded(self) -> bool:
        """The provider said it is too busy right now (a 529 or a 503): asking again later can succeed."""
        return self.status in OVERLOADED_STATUSES or self.error_type == "overloaded_error"

    @classmethod
    def unsupported(cls, provider_id: str, message: str, *, param: str | None = None,
                    code: str = "unsupported_value") -> "ProviderError":
        """The request cannot be translated for this provider: a 400 unless another provider can take it."""
        return cls(provider_id, FailureKind.UNSUPPORTED, 400, message,
                   error_type="invalid_request_error", code=code, param=param)

    @classmethod
    def unwritable(cls, provider_id: str) -> "ProviderError":
        """The request could not be written as JSON (UNWRITABLE_JSON), so nothing was sent.

        The net under the checks that name the field: it is the caller's
        value all the same, so no breaker may be charged with it.
        """
        return cls.unsupported(provider_id, "the request holds a value that cannot be sent as JSON (NaN, Infinity, "
                               "an unpaired surrogate, or nesting that is too deep)", code="invalid_value")

    @classmethod
    def held_back(cls, provider_id: str, status: int, message: str, *, code: str,
                  retry_after_s: float) -> "ProviderError":
        """The gateway kept the call back before sending it: `status` and `code` are what the caller gets."""
        error_type = "rate_limit_error" if status == 429 else "server_error"
        return cls(provider_id, FailureKind.HELD_BACK, status, message, error_type=error_type, code=code,
                   retry_after_s=retry_after_s)

    @classmethod
    def pool_full(cls, provider_id: str) -> "ProviderError":
        """No connection to the provider came free in time: the gateway is busy, the provider proved nothing.

        It used to be a 504 "timed out waiting for the provider" that charged
        the breaker, so about 100 long streams filling one provider's pool
        opened its breaker for every tenant (PERF-01).
        """
        return cls.held_back(provider_id, 503, "no connection to the provider came free in time; the gateway is "
                             "busy", code="gateway_overloaded", retry_after_s=1)

    @classmethod
    def share_full(cls, provider_id: str) -> "ProviderError":
        """The provider has all the calls one backend may have while so few places are free (app/resilience/in_flight.py)."""
        error = cls.held_back(provider_id, 503, "the provider already has as many of the gateway's calls in flight as "
                              "one may have", code="gateway_overloaded", retry_after_s=1)
        error.full = "provider_share"
        return error

    @classmethod
    def no_file_left(cls, provider_id: str) -> "ProviderError":
        """This process has as many files open as it may (app/core/open_files.py), and a connection is one."""
        error = cls.held_back(provider_id, 503, "the gateway could not open a connection to the provider: it has as many "
                              "files open as it may", code="gateway_overloaded", retry_after_s=1)
        error.full = OPEN_FILES
        return error

    @classmethod
    def unusable_reply(cls, provider_id: str, message: str, *, code: str,
                       billed: InferRouteResponse | None = None) -> "ProviderError":
        """The provider answered, but the answer must not be used (it broke the requested schema,
        or a stream had already sent text the reply then left out).

        `billed` is the finished reply. The provider billed it, so the request
        that made it pays for its usage, and it is not sent to another
        provider, which would bill again. Only the usage travels with the
        error: the content is dropped here, so no error path can hand out an
        answer nobody paid for. A 502, which a client may retry: the model,
        asked again, can answer properly. The breaker is not charged, because
        the provider is up and one tenant's hard schema must not take it away
        from everyone else.
        """
        if billed is not None:
            billed = billed.model_copy(update={"content": None, "tool_calls": None, "refusal": None})
        return cls(provider_id, FailureKind.PROVIDER, 502, message, error_type="upstream_error", code=code,
                   provider_answered=True, model=billed.model if billed is not None else None, billed=billed)

    @classmethod
    def unavailable(cls, provider_id: str, message: str, status: int = 502) -> "ProviderError":
        """No usable answer: a timeout, a dropped connection or a reply we cannot read."""
        return cls(provider_id, FailureKind.PROVIDER, status, message, error_type="upstream_error")

    @classmethod
    def no_answer(cls, provider_id: str, message: str, *, model: str | None, status: int = 504) -> "ProviderError":
        """The request went out and no answer came back: a read timeout, or the connection dropped.

        The provider may still be running the call, and bills it if so, but
        never says what for: the gateway charges it as a call of unknown cost
        and does not send it to another provider, which would bill again
        (FailoverChain). A 504 for a timeout, a 502 for a dropped connection.
        """
        return cls(provider_id, FailureKind.PROVIDER, status, message, error_type="upstream_error",
                   unanswered=True, model=model)


class ProviderUnreachable(ProviderError):
    """The request never reached the provider (connection refused, connect timeout).

    Safe to retry anywhere, even for a call with side effects: nothing was sent.
    The vLLM replica pool retries these on another replica.
    """

    def __init__(self, provider_id: str, message: str = "could not connect to the provider"):
        super().__init__(provider_id, FailureKind.PROVIDER, 502, message, error_type="upstream_error")


def not_connected(provider_id: str, error: BaseException, message: str = "could not connect to the provider") -> ProviderError:
    """`error` ended the opening of a connection: the provider's failure, or this process had no file left for it.

    The second said nothing about the provider, and charged every breaker in turn.
    """
    if out_of_files(error):
        return ProviderError.no_file_left(provider_id)
    return ProviderUnreachable(provider_id, message)
