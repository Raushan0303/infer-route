"""The exact cache's key of one request is worked out once, however often it is asked for (SEC-N1)."""
from app.cache import exact_cache
from app.gateway.models import InferRouteRequest


def test_a_request_is_serialised_once_for_the_lookup_the_coalescer_and_the_store(monkeypatch):
    written = []
    write = exact_cache.canonical_json
    monkeypatch.setattr(exact_cache, "canonical_json", lambda request: written.append(request) or write(request))
    request = InferRouteRequest.model_validate(
        {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "the same question"}]})
    keys = {exact_cache.request_hash(request) for _ in range(3)}
    assert (len(written), len(keys)) == (1, 1)
    assert exact_cache.request_hash(request.model_copy(update={"seed": 7})) not in keys  # another request
