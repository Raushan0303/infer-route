"""Strict request bodies for the JSON endpoints beside chat and embeddings (SEC-G15).

Each body is a pydantic model that refuses unknown fields and bounds every
string and list, so a misspelt field is a 400 naming it (it was ignored), a
wrong type is a 400 (some were a 500), and no field can carry megabytes into
a log line or a store. The 400s have chat's shape and codes
(errors.from_validation_error): unsupported_parameter for an unknown field,
missing_required_parameter, invalid_value.

Chat (app/gateway/models.py) and /v1/embeddings (app/gateway/embeddings.py)
have their own strict readers, which take OpenAI's fields; the admin API
checks its bodies in app/gateway/admin.py.
"""
from collections.abc import Iterable
from typing import Annotated, Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from pydantic_core import PydanticSerializationError, to_json

from app.gateway.errors import GatewayError, from_validation_error

# A caller-chosen name or id: one line, short. Control characters would let a
# value forge a log line, and NUL cannot be stored in Postgres text.
Name = Annotated[str, StringConstraints(min_length=1, max_length=256, pattern=r"^[^\x00-\x1f\x7f]+$")]
# Free text a person writes (a reason, a comment): newlines and tabs allowed.
Text = Annotated[str, StringConstraints(max_length=4096, pattern=r"^[^\x00-\x08\x0b\x0c\x0e-\x1f\x7f]*$")]


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


Body = TypeVar("Body", bound=StrictBody)


def parse_body(model: type[Body], body: Any) -> Body:
    """`body` read as `model`, or the 400 that names the first field it gets wrong."""
    try:
        return model.model_validate(body)
    except ValidationError as e:
        raise from_validation_error(e) from None


def refuse_unknown_fields(body: dict, allowed: Iterable[str], *, where: str = "") -> None:
    """A 400 naming the first field of `body` outside `allowed`, as `where` + its name.

    For the bodies whose field values have their own detailed checks in the
    route (feedback, RAG upsert, routing configs): it adds the field set only.
    """
    unknown = sorted(set(body) - set(allowed))
    if unknown:
        raise GatewayError(400, f"Unrecognized request argument supplied: {where}{unknown[0]}",
                           code="unsupported_parameter", param=f"{where}{unknown[0]}")


class RagQueryBody(StrictBody):
    query: str
    namespace: str = "default"
    top_k: int | None = Field(default=None, ge=1, le=100)


class McpRegisterBody(StrictBody):
    replica_id: Name
    endpoint: Annotated[str, StringConstraints(min_length=1, max_length=2048, pattern=r"^[^\x00-\x20\x7f]+$")]


class PromoteBody(StrictBody):
    reason: Text = ""
    new_challenger: Name | None = None
    min_samples: int = Field(default=0, ge=0)


def tool_arguments(body: dict) -> dict:
    """The arguments of an MCP tools/call: `{"payload": {...}}`, or the body itself.

    With "payload", nothing else may stand beside it: a second field was
    silently dropped before. Half of a surrogate pair (an emoji cut in two)
    cannot be written to the tool server: the call failed there, was said to
    have run, and counted against the replica.
    """
    try:
        to_json(body)  # as the MCP client will write it: a walk in Python would hold the event loop
    except PydanticSerializationError:
        raise GatewayError(400, "The tool's arguments hold a lone surrogate (\\ud800-\\udfff), which is no character "
                                "and cannot be sent to the tool", code="invalid_value",
                           param="payload" if "payload" in body else None) from None
    if "payload" not in body:
        return body
    extra = sorted(set(body) - {"payload"})
    if extra:
        raise GatewayError(400, f"Unrecognized request argument supplied: {extra[0]}", code="unsupported_parameter",
                           param=extra[0])
    if not isinstance(body["payload"], dict):
        raise GatewayError(400, "payload must be an object of the tool's arguments", code="invalid_value",
                           param="payload")
    return body["payload"]
