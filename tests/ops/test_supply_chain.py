"""What CI runs and lets in: pinned actions, an audit of the locks, and the secret scan (SEC-N5)."""
import random
import re
import string
import subprocess
from pathlib import Path

import pytest
import yaml

from app.routing.pricing import EMBEDDING_PRICES, MODEL_PRICES, SNAPSHOTS
from ci import secret_scan

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((REPO / ".github" / "workflows").glob("*.yml"))


def _uses(workflow: Path) -> list[str]:
    return re.findall(r"^\s*(?:- )?uses: (.+)$", workflow.read_text(), re.M)


def test_every_action_is_pinned_by_commit_with_its_version_beside_it():
    """A tag moves: whoever can push to the action's repo runs code in this CI under the same name."""
    uses = [line for workflow in WORKFLOWS for line in _uses(workflow)]
    assert len(uses) > 8
    loose = {line for line in uses if not re.fullmatch(r"[\w./-]+@[0-9a-f]{40} # v\d+(\.\d+)*", line)}
    assert not loose


def test_every_job_names_its_runner_and_ends():
    """ubuntu-latest moves to a release with other tools, and a job without a limit hangs for 6 hours."""
    for workflow in WORKFLOWS:
        for name, job in yaml.safe_load(workflow.read_text())["jobs"].items():
            assert job["runs-on"] == "ubuntu-24.04", name
            assert 0 < job["timeout-minutes"] <= 240, name


def _commands(workflow: str) -> str:
    jobs = yaml.safe_load((REPO / ".github/workflows" / workflow).read_text())["jobs"]
    return "\n".join(step.get("run", "") for job in jobs.values() for step in job["steps"])


def test_ci_audits_every_lock_and_scans_for_secrets_with_the_history_there():
    assert "make audit" in _commands("ci.yml") and "make audit" in _commands("nightly.yml")
    makefile = (REPO / "Makefile").read_text()
    recipe = makefile[makefile.index("\naudit:"):].split("\n\n")[0]
    for lock in REPO.glob("*.lock"):
        assert lock.name in recipe, f"make audit leaves {lock.name} out"
    steps = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text())["jobs"]["secret-scan"]["steps"]
    assert steps[0]["with"]["fetch-depth"] == 0
    assert "make secret-scan" in steps[1]["run"]


def test_the_nightly_job_runs_every_smoke_test_so_a_load_test_there_runs_too():
    assert "make test-nightly" in _commands("nightly.yml")
    makefile = (REPO / "Makefile").read_text()
    recipe = makefile[makefile.index("\ntest-nightly:"):].split("\n\n")[0]
    assert "INFERROUTE_TEST_NIGHTLY=1" in recipe
    assert re.search(r"pytest tests/smoke -", recipe), "the whole folder, not some of its files"


_ALPHABET = string.ascii_letters + string.digits
_SYMBOLS = _ALPHABET + "!#%&*@^"
_RANDOM = random.Random(7)  # made here, so this file holds nothing the scan would find


def _made_up(prefix: str, length: int = 40, alphabet: str = _ALPHABET) -> str:
    return prefix + "7" + "".join(_RANDOM.choice(alphabet) for _ in range(length - 1))


CREDENTIALS = {
    "Anthropic key": _made_up("sk-ant-api03-"), "OpenRouter key": _made_up("sk-or-v1-"),
    "Langfuse secret key": _made_up("sk-lf-"), "OpenAI key": _made_up("sk-proj-"),
    "Google API key": _made_up("AIza", 35), "Groq key": _made_up("gsk_"),
    "AWS access key": _made_up("AKIA", 16, string.ascii_uppercase + string.digits),
    "GitHub token": _made_up("ghp_", 36), "Slack token or webhook": _made_up("xoxb-"),
    "InferRoute key": _made_up("ir_"), "private key": "-----BEGIN RSA " + "PRIVATE KEY-----",
    "JSON web token": ".".join((_made_up("eyJ", 30), _made_up("eyJ", 60), _made_up("", 43))),
    "password in a URL": _made_up("postgresql://app:", 24) + "@db.internal/inferroute",
    "bearer token": _made_up("Bearer "), "value of a secret's name": _made_up(""),
    "value of a secret's name, in code": _made_up(""),
    "value of a secret's name, on its own line": _made_up("a!", 20, _SYMBOLS),
}
_HEX = "0123456789abcdef"


@pytest.mark.parametrize("kind", secret_scan.KINDS)
def test_a_real_looking_credential_of_each_kind_is_found_once_under_its_own_name(kind):
    line = {"value of a secret's name, on its own line": "KEY={}",
            "value of a secret's name, in code": 'KEY: str = "{}"'}.get(kind, 'KEY = "{}"').format(CREDENTIALS[kind])
    [finding] = secret_scan.scan([("a.py:1", line), ("b.py:2", line)])
    assert (finding.where, finding.kind) == ("a.py:1", kind)
    assert not secret_scan.scan([("a.py:1", line)], allowed=frozenset({finding.fingerprint}))


@pytest.mark.parametrize("line", [
    'key = "sk-ant-test-key-not-a-real-one"', "postgresql://postgres:postgres@localhost:5432/x",
    "postgresql://app:${POSTGRES_PASSWORD}@db/inferroute", "INFERROUTE_ANTHROPIC_API_KEY=sk-ant-...",
    "sk-aaaaaaaaaaaaaaaaaaaaaaaaaaaa1", "https://example.com/a:path/with@sign",
    "INFERROUTE_ADMIN_TOKEN=${ADMIN_TOKEN_FROM_THE_STORE_1}", "admin_token = make_admin_token_for_tenant_1(folder)",
    "key=settings.provider_2_api_key_for_x9", "POSTGRES_PASSWORD=postgres", 'cache_key = "aaaaaaaaaaaaaaaaaaaaaaaa1"',
    "DB_PASSWORD=$(cat /run/secrets/db_password_2)", "DB_PASSWORD=<the-password-of-db-2>", 'key = "{tenant_1_id}:usage:2026"',
    'call("/v1/admin/keys", "/v1/admin/tenants/by-name-2")', 'get(TOKEN, "?tenant_id=t_0123456789abcdef")',
    "    cost_per_1k_tokens=cost_per_1k_tokens,", "output_tokens=_GPT_4O_MINI_IMAGE_TOKENS", r'KEYS = {"API key": r"\b(sk-[\w-]{20,}x7)"}', 'monkeypatch.setenv("ADMIN_TOKEN", "")',
    'BYPASS_REASON: str = "a9d8f7e6c5b4a3f2e1d0"', 'admin_token: str = settings.admin_token or "not-set-in-this-test"',
    'api_key = f"sk-live-{uuid.uuid4().hex}"', 'KEYS = [f"tenant-7/{request.headers[0]}/x"]', 'KEY = r"a9d8f7e6c5b4a3f2e1d0"',
    "  api_key: make_api_key_1(tenant,number)", 'KEY = "tenant_of(request_12)|x"',
])
def test_a_placeholder_is_not_a_finding(line):
    assert secret_scan.scan([("a.py:1", line)]) == []


@pytest.mark.parametrize("line", [
    "INFERROUTE_ADMIN_TOKEN={}", "INFERROUTE_TENANT_ID_SECRET={}", "INFERROUTE_METRICS_TOKEN: {}",
    'export INFERROUTE_ADMIN_TOKEN="{}"; make serve', '  "admin_token": "{}",', "REDIS_PASSWORD='{}'",
    "python -m app.admin --admin-token {} keys list", "curl -H 'Authorization: Bearer {}' http://gw:8070/metrics",
])
def test_the_gateway_s_own_secrets_have_no_shape_and_are_found_by_their_name(line):
    """Both master secrets are `openssl rand -hex 32`: the scan that promised to know them saw neither."""
    for length in (64, 32):
        secret = _made_up("", length, _HEX)
        [finding] = secret_scan.scan([("a:1", line.format(secret))])
        assert finding.fingerprint == secret_scan.fingerprint(secret)


@pytest.mark.parametrize("line", [
    'monkeypatch.setenv("INFERROUTE_ADMIN_TOKEN", "{}")', "os.environ.setdefault('ADMIN_TOKEN', '{}')",
    'os.environ["ADMIN_TOKEN"] = "{}"', 'ADMIN_TOKEN: str = "{}"', 'admin_token: str | None = "{}"',
    'metrics_token: Annotated[str, Secret] = "{}"', 'admin_token=SecretStr("{}")', "admin_token: SecretStr = SecretStr('{}')",
    'tenant_secret: SecretStr = Field(default=SecretStr("{}"))', 'token = os.getenv("ADMIN_TOKEN") or "{}"',
    "token = os.environ.get('ADMIN_TOKEN', '{}')", 'token = settings.admin_token or b"{}"', 'SECRET = b"{}"',
    'ADMIN_TOKEN = ("{}")', 'ADMIN_TOKEN = f"{}"', 'ADMIN_TOKEN = """{}"""', "ADMIN_TOKEN = '''{}'''",
    'ADMIN_KEYS = ["{}"]', 'ADMIN_KEYS: set[str] = {{"{}", other}}', 'monkeypatch.setenv(name="ADMIN_TOKEN", value="{}")',
    'admin_token: Annotated[str, Field(min_length=1)] = "{}"',
    "ADMIN_TOKENS={}", "DB_CREDENTIALS={}", "KEY_PASSPHRASE: {}", 'ADMIN_SECRET_VALUE="{}"', "DBPASS={}",
])
def test_a_secret_is_found_in_the_shapes_python_code_gives_it(line):
    """All of these went unseen, while the notes said the scan finds the gateway's own secrets by name (OPS-T1)."""
    secret = _made_up("", 64, _HEX)
    [finding] = secret_scan.scan([("a:1", line.format(secret))])
    assert finding.fingerprint == secret_scan.fingerprint(secret)


@pytest.mark.parametrize("line", [
    "POSTGRES_PASSWORD={}", "export DB_PASS={}  # the ledger's", "  password: {}", '"password": "{}",', "password='{}'",
])
def test_a_password_with_symbols_is_found_by_its_name(line):
    for ending in ("", "!", "=", ").}"):
        password = _made_up("aB!", 20, _SYMBOLS) + ending
        [finding] = secret_scan.scan([("a:1", line.format(password))])
        assert finding.fingerprint == secret_scan.fingerprint(password)


@pytest.mark.parametrize("line", [
    "SUPABASE_KEY={}", 'jwt = "{}"', "the reply had {}, cut here", "is it `{}`?", "https://x.test/cb?t={}&next=1"])
def test_a_json_web_token_is_found_with_or_without_a_name(line):
    token = CREDENTIALS["JSON web token"]
    [finding] = secret_scan.scan([("a:1", line.format(token))])
    assert finding == ("a:1", "JSON web token", secret_scan.fingerprint(token))


@pytest.mark.parametrize("line", ["the admin token {}.", "ADMIN_TOKEN == '{}'", "ADMIN_TOKEN:={}}}", "a_token := {},"])
def test_a_secret_is_found_whatever_ends_it(line):
    assert len(secret_scan.scan([("a:1", line.format(_made_up("", 64, _HEX)))])) == 1


def _models() -> list[str]:
    """Every model the gateway prices, and longer names of providers it may be pointed at."""
    return sorted({*MODEL_PRICES, *SNAPSHOTS, *EMBEDDING_PRICES}) + [
        "meta-llama/Llama-3.3-70B-Instruct", "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "openrouter/anthropic/claude-opus-4-5-20251101", "gemini-2.5-flash-preview-09-2025",
        "meta-llama/llama-4-scout-17b-16e-instruct", "text-embedding-ada-002", "Qwen/Qwen2.5-72B-Instruct"]


@pytest.mark.parametrize("model", _models())
def test_a_model_s_name_beside_a_key_or_a_token_is_not_a_finding(model):
    """USD_PER_TOKEN = "text-embedding-3-small" was one: the allow list would have grown with the price list."""
    for line in ('MODEL, USD_PER_TOKEN = "{}", 0.02', 'cache_key: "{}"', "PRICE_PER_TOKEN: {}", "MODEL_KEY={}"):
        assert secret_scan.scan([("a.py:1", line.format(model))]) == [], line


def test_random_text_with_separators_in_it_does_not_pass_for_a_model_s_name():
    for _ in range(300):
        parts = [_made_up("", 8, _ALPHABET) for _ in range(4)]
        assert len(secret_scan.scan([("a:1", f'API_KEY="{"-".join(parts)}"')])) == 1


@pytest.mark.parametrize("password", [_made_up("", 10), _made_up("kdjfhgtr", 2, string.digits)])
def test_a_short_random_password_in_a_url_is_found(password):
    [finding] = secret_scan.scan([("a:1", f"redis://:{password}@ledger:6379/0")])
    assert finding.kind == "password in a URL"


def test_a_password_with_symbols_and_no_digit_is_found():
    password = "".join(_RANDOM.sample(string.ascii_letters, 18)) + "#"
    assert len(secret_scan.scan([("a:1", f"DB_PASSWORD={password}")])) == 1


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """An empty git repo of the test's own, as the working directory."""
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)

    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                        *args], check=True, capture_output=True)
    git("init", "-q")
    return tmp_path, git


def test_a_key_a_later_commit_removed_is_found_in_the_history_and_never_printed(repo, capsys):
    folder, git = repo
    key = CREDENTIALS["Anthropic key"]
    for text in (f"KEY={key}\n", "KEY=\n"):
        (folder / "settings.txt").write_text(text)
        git("add", "settings.txt")
        git("commit", "-q", "-m", "a change")
        if key in text:
            assert secret_scan.main([]) == 1
            assert "settings.txt:1: Anthropic key" in capsys.readouterr().out
    assert secret_scan.main([]) == 0
    capsys.readouterr()
    assert secret_scan.main(["--history"]) == 1
    out = capsys.readouterr().out
    assert "settings.txt: Anthropic key" in out and key not in out and key[-20:] not in out


def test_a_file_git_does_not_track_is_left_unread(repo, capsys):
    folder, _ = repo
    (folder / ".env").write_text(f"KEY={CREDENTIALS['OpenAI key']}\n")
    assert secret_scan.main([]) == 0


def test_a_folder_git_cannot_read_is_an_error_not_a_clean_result(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "nowhere"))
    assert secret_scan.main(["--history"]) == 2
    assert "git failed" in capsys.readouterr().err


def test_a_key_typed_while_resolving_a_merge_is_found_in_the_history(repo, capsys):
    """`git log -p` shows nothing for a merge unless it is asked to, and no other commit has that line."""
    folder, git = repo
    settings = folder / "settings.txt"

    def commit(text: str) -> None:
        settings.write_text(text)
        git("add", "settings.txt")
        git("commit", "-q", "-m", "a change")

    commit("KEY=\n")
    git("checkout", "-q", "-b", "theirs")
    commit("KEY=theirs\n")
    git("checkout", "-q", "-")
    commit("KEY=ours\n")
    with pytest.raises(subprocess.CalledProcessError):  # the conflict
        git("merge", "-q", "theirs")
    commit(f"KEY={CREDENTIALS['Groq key']}\n")
    commit("KEY=\n")
    assert secret_scan.main(["--history"]) == 1
    assert "settings.txt: Groq key" in capsys.readouterr().out


def test_an_added_line_that_looks_like_a_diff_s_header_is_read_as_a_line(repo, capsys):
    folder, git = repo
    notes = folder / "notes.txt"
    for text in ("-- old\nend", f"end\n++ {CREDENTIALS['AWS access key']}",
                 f"a form feed \x0c {CREDENTIALS['Google API key']}\n@@ -1 +1 @@\n", "gone\n"):
        notes.write_text(text)
        git("add", "notes.txt")
        git("commit", "-q", "-m", "a change")
    assert secret_scan.main(["--history"]) == 1
    out = capsys.readouterr().out
    assert "notes.txt: AWS access key" in out and "notes.txt: Google API key" in out
