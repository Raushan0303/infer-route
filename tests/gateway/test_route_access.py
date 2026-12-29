"""Every route, walked as no key, tenant A, tenant B, the admin token, the read-only admin token and a
provisioning token (auth_mode "keys").

The routes come from the app itself (app.routes), so a route added without a
rule in RULES fails test_every_route_has_an_access_rule, and its author has to
say who may call it. Each rule is then checked for each caller: who is let in,
and the status and code that refuse the others. Then the wall between tenants:
tenant B reads everything it may, tenant A calls every route a tenant may, and
B reads again. B's answers must not change: nothing A does may show through.
"""
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import pytest
import pytest_asyncio

from app.auth.authenticator import Authenticator, FailedAuthThrottle
from app.auth.keys import PROVISIONING_SCOPES
from app.core.config import settings
from app.evals.feedback import FeedbackStore
from app.gateway import usage_export
from app.experiments.ab_router import ABRouter
from app.main import app
from app.mcp.registry import MCPRegistry
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import VectorStore
from app.routing.config_registry import RoutingConfig
from tests.gateway.app_harness import ADMIN_TOKEN, READONLY_ADMIN_TOKEN
from tests.rag.fake_postgres import NoRagTable

try:  # FastAPI 0.120+ keeps an included router as one entry of app.routes
    from fastapi.routing import iter_route_contexts
except ImportError:  # earlier releases copy each included route into app.routes
    iter_route_contexts = None

# Who a route lets in.
ANYONE = "anyone"      # no key needed
TENANTS = "tenants"    # a tenant's key; the admin token is not a tenant (403 admin_not_a_tenant)
KEYED = "keyed"        # a tenant's key (its own data) or the admin token (any tenant's)
ADMIN = "admin"        # the admin token only (403 admin_required for a tenant)
SCRAPER = "scraper"    # the metrics or admin token (401 for a tenant's key)

CALLERS = ("no key", "tenant A", "tenant B", "admin", "readonly admin", "provisioner")
OPERATORS = ("readonly admin", "provisioner")  # tokens that are neither a tenant nor the admin
# Served at the root, and behind a proxy prefix (uvicorn --root-path /api): the
# rules hold for the path the router matches, whatever prefix the request carries.
ROOT_PATHS = ("", "/api")
TENANT_A, TENANT_B = "acme", "globex"
PROVISIONED_PREFIX = "initech"  # the walk's provisioning token acts on tenants named initech*
# What tenant A puts in, so a leak of it is easy to see in B's answers.
A_SECRET = "acme-private-refund-policy"


@dataclass(frozen=True)
class Call:
    path: str
    body: dict | None = None


@dataclass(frozen=True)
class Rule:
    who: str
    call: Call
    # The admin token's call, when it differs (it names the tenant it reads).
    admin_call: Call | None = None
    # Tenant data a tenant reads: B's answer must not change when A acts.
    reads: bool = False
    # Takes ?tenant=: a tenant naming another is refused (403 other_tenant).
    names_tenant: bool = False
    # The read-only admin and the provisioning token: True = let in, else the
    # (status, code) that refuses them (None: the default, operator_refusal()).
    readonly: bool | tuple | None = None
    provisioner: bool | tuple | None = None

    def call_for(self, caller: str) -> Call:
        reads_as_admin = caller in ("admin", "readonly admin")
        return self.admin_call if reads_as_admin and self.admin_call else self.call

    def operator_outcome(self, caller: str) -> bool | tuple:
        if self.who == ANYONE:
            return True
        outcome = self.readonly if caller == "readonly admin" else self.provisioner
        return operator_refusal(self) if outcome is None else outcome


def operator_refusal(rule: "Rule") -> tuple[int, str]:
    """How a route refuses an operator token it does not serve."""
    if rule.who == SCRAPER:
        return 401, "invalid_api_key"  # the scrape takes the metrics or the admin token only
    if rule.call.path in ("/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"):
        return 403, "admin_required"  # the docs guard, before the operator fence
    return 403, "insufficient_scope"


def _chat(content: str) -> dict:
    return {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": content}]}


# (method, route path) -> its rule. HEAD answers as GET does, so it is not listed.
RULES: dict[tuple[str, str], Rule] = {
    ("GET", "/openapi.json"): Rule(ADMIN, Call("/openapi.json")),
    ("GET", "/docs"): Rule(ADMIN, Call("/docs")),
    ("GET", "/docs/oauth2-redirect"): Rule(ADMIN, Call("/docs/oauth2-redirect")),
    ("GET", "/redoc"): Rule(ADMIN, Call("/redoc")),
    ("GET", "/metrics"): Rule(SCRAPER, Call("/metrics")),
    ("GET", "/v1/health"): Rule(ANYONE, Call("/v1/health"), reads=True),
    ("GET", "/v1/health/live"): Rule(ANYONE, Call("/v1/health/live"), reads=True),
    ("GET", "/v1/health/ready"): Rule(ANYONE, Call("/v1/health/ready"), reads=True),
    ("POST", "/v1/chat/completions"): Rule(TENANTS, Call("/v1/chat/completions", _chat(A_SECRET))),
    ("POST", "/v1/feedback"): Rule(TENANTS, Call("/v1/feedback", {"trace_id": A_SECRET, "thumbs": "down"})),
    ("GET", "/v1/feedback/stats"): Rule(KEYED, Call("/v1/feedback/stats"), reads=True, names_tenant=True,
                                        readonly=True),
    ("POST", "/v1/experiments/promote"): Rule(ADMIN, Call("/v1/experiments/promote", {"min_samples": 0})),
    ("GET", "/v1/experiments/swaps"): Rule(ADMIN, Call("/v1/experiments/swaps"), readonly=True),
    ("GET", "/v1/experiments/stats"): Rule(ADMIN, Call("/v1/experiments/stats"), readonly=True),
    ("POST", "/v1/embeddings"): Rule(TENANTS, Call("/v1/embeddings", {"input": A_SECRET})),
    ("POST", "/v1/rag/query"): Rule(TENANTS, Call("/v1/rag/query", {"namespace": "faq", "query": "refund policy"}),
                                    reads=True),
    ("POST", "/v1/rag/upsert"): Rule(TENANTS, Call("/v1/rag/upsert", {
        "namespace": "faq", "documents": [{"id": "faq-1", "content": f"refund policy: {A_SECRET}"}]})),
    ("POST", "/v1/rag/delete"): Rule(TENANTS, Call("/v1/rag/delete", {"namespace": "faq", "ids": ["faq-2"]})),
    ("POST", "/v1/mcp/tools/{tool_name}/invoke"): Rule(TENANTS, Call("/v1/mcp/tools/search/invoke",
                                                                     {"payload": {"q": A_SECRET}})),
    ("POST", "/v1/mcp/servers/register"): Rule(ADMIN, Call("/v1/mcp/servers/register",
                                                           {"replica_id": "r1", "endpoint": "http://127.0.0.1:9/"})),
    ("POST", "/v1/mcp/tools/{tool_name}/register"): Rule(ADMIN, Call(
        "/v1/mcp/tools/search/register", {"replica_id": "r2", "endpoint": "http://127.0.0.1:9/"})),
    ("DELETE", "/v1/mcp/replicas/{replica_id}"): Rule(ADMIN, Call("/v1/mcp/replicas/r-unknown")),
    ("GET", "/v1/mcp/tools"): Rule(KEYED, Call("/v1/mcp/tools"), reads=True),
    ("GET", "/v1/routing/configs"): Rule(KEYED, Call("/v1/routing/configs"),
                                         Call("/v1/routing/configs?tenant=acme"), reads=True, names_tenant=True,
                                         readonly=True),
    ("POST", "/v1/routing/configs"): Rule(ADMIN, Call("/v1/routing/configs",
                                                      {"tenant": TENANT_A, "config_id": "cfg", "targets": []})),
    ("GET", "/v1/routing/configs/{config_id}"): Rule(KEYED, Call("/v1/routing/configs/cfg"),
                                                     Call("/v1/routing/configs/cfg?tenant=acme"), reads=True,
                                                     names_tenant=True, readonly=True),
    ("DELETE", "/v1/routing/configs/{config_id}"): Rule(ADMIN, Call("/v1/routing/configs/cfg?tenant=acme")),
    ("GET", "/v1/models"): Rule(KEYED, Call("/v1/models"), reads=True),
    ("GET", "/v1/models/{model:path}"): Rule(KEYED, Call("/v1/models/claude-sonnet-5-5"), reads=True),
    ("GET", "/v1/usage"): Rule(KEYED, Call("/v1/usage"), Call("/v1/usage?tenant=acme"), reads=True,
                               names_tenant=True, readonly=True),
    ("POST", "/v1/admin/keys"): Rule(ADMIN, Call("/v1/admin/keys", {"tenant": "initech", "name": "walk"}),
                                     provisioner=True),
    ("GET", "/v1/admin/keys"): Rule(ADMIN, Call("/v1/admin/keys"), readonly=True, provisioner=True),
    ("POST", "/v1/admin/keys/{key_id}/revoke"): Rule(ADMIN, Call("/v1/admin/keys/key_unknown/revoke"),
                                                     provisioner=True),
    ("POST", "/v1/admin/keys/{key_id}/rotate"): Rule(ADMIN, Call("/v1/admin/keys/key_unknown/rotate"),
                                                     provisioner=True),
    ("POST", "/v1/admin/tenants"): Rule(ADMIN, Call("/v1/admin/tenants", {"tenant": "initech-walk"}),
                                        provisioner=True),
    ("GET", "/v1/admin/tenants"): Rule(ADMIN, Call("/v1/admin/tenants"), readonly=True, provisioner=True),
    ("GET", "/v1/admin/tenants/{tenant}"): Rule(ADMIN, Call("/v1/admin/tenants/acme"), readonly=True,
                                                provisioner=(403, "other_tenant")),
    ("PUT", "/v1/admin/tenants/{tenant}"): Rule(ADMIN, Call("/v1/admin/tenants/initech",
                                                            {"limits": {"requests_per_minute": 60}})),
    ("DELETE", "/v1/admin/tenants/{tenant}"): Rule(ADMIN, Call("/v1/admin/tenants/initech-gone")),
    ("POST", "/v1/admin/provisioning-tokens"): Rule(ADMIN, Call("/v1/admin/provisioning-tokens", {
        "name": "walk", "tenant_prefix": "walk-", "scopes": ["read"]})),
    ("GET", "/v1/admin/provisioning-tokens"): Rule(ADMIN, Call("/v1/admin/provisioning-tokens"), readonly=True),
    ("POST", "/v1/admin/provisioning-tokens/{token_id}/revoke"): Rule(ADMIN, Call(
        "/v1/admin/provisioning-tokens/ptk_unknown/revoke")),
    ("GET", "/v1/admin/audit"): Rule(ADMIN, Call("/v1/admin/audit"), readonly=True),
    # The bill (package 11). Each call is answered before Postgres would be needed, or from the empty one below.
    ("GET", "/v1/admin/usage/export"): Rule(ADMIN, Call("/v1/admin/usage/export?tenant=acme&period=not-a-month"),
                                            readonly=True),
    ("GET", "/v1/admin/usage/periods"): Rule(ADMIN, Call("/v1/admin/usage/periods"), readonly=True),
    ("POST", "/v1/admin/usage/periods/{period}/close"): Rule(ADMIN, Call("/v1/admin/usage/periods/2999-01/close")),
}

# (who, caller) -> the (status, error code) that refuses the caller; absent: let in.
REFUSALS = {
    (TENANTS, "no key"): (401, "missing_api_key"),
    (TENANTS, "admin"): (403, "admin_not_a_tenant"),
    (KEYED, "no key"): (401, "missing_api_key"),
    (ADMIN, "no key"): (401, "missing_api_key"),
    (ADMIN, "tenant A"): (403, "admin_required"),
    (ADMIN, "tenant B"): (403, "admin_required"),
    (SCRAPER, "no key"): (401, "invalid_api_key"),
    (SCRAPER, "tenant A"): (401, "invalid_api_key"),
    (SCRAPER, "tenant B"): (401, "invalid_api_key"),
}


def app_routes() -> set[tuple[str, str]]:
    """(method, path) of every route the app serves, read from the app itself."""
    routes = iter_route_contexts(app.routes) if iter_route_contexts else app.routes
    return {(method, route.path) for route in routes for method in (route.methods or ()) if method != "HEAD"}


def test_every_route_has_an_access_rule():
    served = app_routes()
    assert served - RULES.keys() == set(), "a route has no rule in RULES: say who may call it"
    assert RULES.keys() - served == set(), "RULES names a route the app no longer serves"


class FakeMCPGateway:
    async def invoke(self, tool_name, payload, *, caller=None, deadline_s=None, hold=None):
        return {"answered": True}

    async def discover(self, endpoint, replica_id):
        return ["search"]


class InMemoryConfigs:
    """The routing-config registry's interface, kept in memory (the real one needs Postgres)."""

    def __init__(self):
        self._configs: dict[tuple[str, str], RoutingConfig] = {}

    async def create(self, config: RoutingConfig) -> bool:
        self._configs[(config.tenant_id, config.config_id)] = config
        return True

    async def get(self, tenant_id: str, config_id: str) -> RoutingConfig | None:
        return self._configs.get((tenant_id, config_id))

    async def list_configs(self, tenant_id: str) -> list[dict]:
        return [{"config_id": c.config_id, "name": c.name} for (t, _), c in self._configs.items() if t == tenant_id]

    async def delete(self, tenant_id: str, config_id: str) -> bool:
        return self._configs.pop((tenant_id, config_id), None) is not None

    async def forget_tenant(self, tenant_id: str) -> int:
        return 0  # nothing cached: every read is from the dict


class TenantRowsDatabase:
    """Postgres as a tenant deletion sees it, with every table empty (the JSON key store deletes rows here)."""

    async def get_pool(self):
        return self

    @asynccontextmanager
    async def acquire(self, **_):
        yield self

    @asynccontextmanager
    async def transaction(self):
        yield

    async def fetchval(self, sql, *args):
        return True

    async def execute(self, sql, *args):
        return "DELETE 0"

    async def fetch(self, sql, *args):
        return []


class FakeEmbedder:
    model = settings.rag_embedding_model

    async def embed_with_usage(self, texts: list[str], **options) -> tuple[list[list[float]], int]:
        return [[float(len(text)), 1.0] for text in texts], len(texts)


@dataclass
class Walk:
    harness: object
    keys: dict[str, str] = field(default_factory=dict)
    root_path: str = ""

    async def send(self, method: str, rule: Rule, caller: str, *, path: str | None = None):
        call = rule.call_for(caller)
        return await self.harness.request(method, path or call.path, key=self.keys.get(caller), json=call.body,
                                          root_path=self.root_path)


@pytest_asyncio.fixture
async def walk(harness, request):
    """The app in keys mode, with a working backend behind every route, and a key for each caller.

    Served at the root unless the test is parametrized with a root_path.
    """
    harness.sonnet()
    harness.monkeypatch.setattr(usage_export, "db", TenantRowsDatabase())  # the closed periods: none
    store = VectorStore(NoRagTable())  # it answers, so that a deletion is one
    embedder = FakeEmbedder()
    harness.set_state(
        feedback_store=FeedbackStore(), ab_router=ABRouter(), config_registry=InMemoryConfigs(),
        mcp_registry=MCPRegistry(), mcp_gateway=FakeMCPGateway(), rag_embedding=embedder, db=TenantRowsDatabase(),
        # No RAG query cache: an upsert does not clear it, so A's own read after A's upsert
        # would be its cached read from before. The cache's wall: tests/gateway/test_tenant_walls.py.
        rag_service=RAGService(store, HybridRetriever(store, embedder)))
    # The walk sends ~30 unkeyed requests from one address: more failures than the throttle allows.
    harness.set_state(auth=Authenticator(mode="keys", registry=harness.keys, admin_token=ADMIN_TOKEN,
                                         readonly_admin_token=READONLY_ADMIN_TOKEN,
                                         throttle=FailedAuthThrottle(limit=1_000_000)))
    provisioner, _ = await harness.keys.issue_provisioning_token("walk", PROVISIONED_PREFIX, PROVISIONING_SCOPES)
    walk = Walk(harness, {"tenant A": await harness.issue(TENANT_A), "tenant B": await harness.issue(TENANT_B),
                          "admin": ADMIN_TOKEN, "readonly admin": READONLY_ADMIN_TOKEN, "provisioner": provisioner},
                root_path=getattr(request, "param", ""))
    return walk


def _refusal(response) -> tuple[int, str | None]:
    error = response.json().get("error") if response.headers.get("content-type", "").startswith(
        "application/json") else None
    return response.status_code, (error or {}).get("code")


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", CALLERS)
@pytest.mark.parametrize("method,path", sorted(RULES))
@pytest.mark.parametrize("walk", ROOT_PATHS, indirect=True, ids=lambda root: f"root_path={root!r}")
async def test_each_caller_is_let_in_or_refused_as_the_routes_rule_says(walk, method, path, caller):
    rule = RULES[(method, path)]
    r = await walk.send(method, rule, caller)
    if caller in OPERATORS:
        outcome = rule.operator_outcome(caller)
        refusal = None if outcome is True else outcome
    else:
        refusal = REFUSALS.get((rule.who, caller))
    if refusal is None:
        assert r.status_code not in (401, 403) and r.status_code < 500, (r.status_code, r.text[:300])
    else:
        assert _refusal(r) == refusal, (r.status_code, r.text[:300])


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path", sorted(key for key, rule in RULES.items() if rule.names_tenant))
@pytest.mark.parametrize("walk", ROOT_PATHS, indirect=True, ids=lambda root: f"root_path={root!r}")
async def test_a_tenant_naming_another_tenant_is_refused(walk, method, path):
    rule = RULES[(method, path)]
    separator = "&" if "?" in rule.call.path else "?"
    r = await walk.send(method, rule, "tenant B", path=f"{rule.call.path}{separator}tenant={TENANT_A}")
    assert _refusal(r) == (403, "other_tenant"), r.text[:300]


async def _reads(walk: Walk, caller: str) -> dict[tuple[str, str], tuple[int, str]]:
    return {(method, path): ((r := await walk.send(method, rule, caller)).status_code, r.text)
            for (method, path), rule in sorted(RULES.items()) if rule.reads}


@pytest.mark.asyncio
async def test_nothing_tenant_a_does_shows_in_what_tenant_b_reads(walk):
    b_before, a_before = await _reads(walk, "tenant B"), await _reads(walk, "tenant A")
    for (method, path), rule in sorted(RULES.items()):
        if rule.who in (ANYONE, TENANTS, KEYED):
            r = await walk.send(method, rule, "tenant A")
            assert r.status_code not in (401, 403) and r.status_code < 500, (method, path, r.text[:300])
    b_after, a_after = await _reads(walk, "tenant B"), await _reads(walk, "tenant A")

    changed_for_b = [route for route in b_before if b_before[route] != b_after[route]]
    assert changed_for_b == [], f"tenant A's calls changed what tenant B reads: {changed_for_b}"
    assert not any(A_SECRET in text for _, text in b_after.values())
    # The control: A's calls did leave something A reads, so B's unchanged view means the wall held.
    changed_for_a = {route for route in a_before if a_before[route] != a_after[route]}
    assert {("GET", "/v1/feedback/stats"), ("POST", "/v1/rag/query")} <= changed_for_a


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/openapi.json", "/docs", "/redoc"])
async def test_in_open_mode_the_api_docs_stay_open_to_the_developer(harness, path):
    harness.open_mode()
    r = await harness.request("GET", path)
    assert r.status_code == 200, r.text[:300]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"[1]", b"not json"])
async def test_a_feedback_body_that_is_not_a_json_object_is_the_callers_400(walk, body):
    r = await walk.harness.request("POST", "/v1/feedback", key=walk.keys["tenant A"], content=body,
                                   headers={"Content-Type": "application/json"})
    assert _refusal(r) == (400, "invalid_json"), r.text[:300]
