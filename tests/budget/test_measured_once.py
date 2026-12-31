"""The input bound of one request is worked out once, however often it is asked for (SEC-N1)."""
from app.budget import estimate
from app.gateway.models import InferRouteRequest


def test_a_request_is_measured_once_for_the_quota_the_budget_and_every_attempt(monkeypatch):
    walked = []
    walk = estimate._message_bytes_and_images
    monkeypatch.setattr(estimate, "_message_bytes_and_images", lambda message: walked.append(message) or walk(message))
    request = InferRouteRequest.model_validate(
        {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "how long is this?"}]})
    bounds = [estimate.measure_input(request, bytes_per_token=2.0, tokens_per_image=5000) for _ in range(3)]
    assert len(walked) == 1
    assert bounds[0] == bounds[1] == bounds[2]
    longer = request.model_copy(update={"messages": request.messages * 2})  # a changed copy is another request
    assert estimate.measure_input(longer, bytes_per_token=2.0, tokens_per_image=5000).tokens > bounds[0].tokens
