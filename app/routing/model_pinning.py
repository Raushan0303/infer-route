"""Which providers may serve a request, decided by the model it names.

"auto", "default" or an empty model leaves the choice to the router
(complexity tiers, A/B experiments). Any other name pins the request: it is
served by exactly that model, failing over only among providers that serve
it, or it fails with model_not_found. "provider/model" picks the provider
too; "provider/auto" means that provider's default model.
"""
from dataclasses import dataclass

from app.routing.strategies import ProviderHealth

AUTO_MODELS = frozenset({"", "auto", "default"})


class ModelNotServed(LookupError):
    """No registered provider serves the named model."""

    def __init__(self, model: str):
        super().__init__(f"The model {model!r} does not exist or is not served by this gateway")
        self.model = model


class UnsupportedInput(ValueError):
    """The providers serving this request cannot take part of its input (images, ...)."""

    def __init__(self, message: str, param: str | None = None):
        super().__init__(message)
        self.param = param


@dataclass(frozen=True)
class ModelTarget:
    model: str  # the name adapters see: the requested model, without a provider prefix
    provider_id: str | None = None  # set by the "provider/model" syntax

    @property
    def is_auto(self) -> bool:
        return self.model in AUTO_MODELS

    @property
    def is_pinned(self) -> bool:
        """True when the request names a model or a provider, so tiers and A/B must not apply."""
        return not self.is_auto or self.provider_id is not None


def parse_model(requested: str, providers: list[ProviderHealth]) -> ModelTarget:
    requested = (requested or "").strip()
    prefix, slash, rest = requested.partition("/")
    if slash and prefix in {p.provider_id for p in providers}:
        # Model ids may contain a slash themselves (Groq's "openai/gpt-oss-120b"):
        # when a provider serves the full name, it is a model, not a prefix.
        if not any(p.has_catalog and p.serves(requested) for p in providers):
            return ModelTarget(model=rest or "auto", provider_id=prefix)
    return ModelTarget(model=requested or "auto")


def is_auto_model(requested: str) -> bool:
    return (requested or "").strip() in AUTO_MODELS


def serving_providers(target: ModelTarget, providers: list[ProviderHealth]) -> list[ProviderHealth]:
    """Providers that serve the target, the ones whose default it is first."""
    candidates = [
        p for p in providers
        if (target.provider_id is None or p.provider_id == target.provider_id)
        and (target.is_auto or p.serves(target.model))
    ]
    return sorted(candidates, key=lambda p: p.default_model != target.model)


def image_capable(providers: list[ProviderHealth]) -> list[ProviderHealth]:
    return [p for p in providers if p.accepts_images]
