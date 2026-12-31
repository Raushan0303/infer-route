"""The production image, checked from its Dockerfile without building it.

What each test holds the file to, and why: a pinned base (two builds a month
apart get the same interpreter), a user that is not root (a hole in the app
is not root in the container), the runtime lock installed with hashes (no
test tools, no unpinned or swapped package), only the app copied in (no .env,
no key store, no tests), files written where that user may write, a health
check, and the production entrypoint as PID 1.
"""
import ast
import posixpath
import re
import shlex
import sys
from importlib.metadata import packages_distributions

from tests.dockerfile import REPO, dockerignore_rules, exec_form, healthcheck_argv, instructions

INSTRUCTIONS = instructions()


def _all(keyword: str) -> list[str]:
    return [i.arguments for i in INSTRUCTIONS if i.keyword == keyword]


def _arg_defaults() -> dict[str, str]:
    defaults = {}
    for argument in _all("ARG"):
        name, _, value = argument.partition("=")
        defaults[name] = value
    return defaults


def _env() -> dict[str, str]:
    env: dict[str, str] = {}
    for argument in _all("ENV"):
        for pair in shlex.split(argument):
            name, _, value = pair.partition("=")
            env[name] = value
    return env


def _copy_sources() -> list[str]:
    sources = []
    for argument in _all("COPY"):
        parts = [p for p in shlex.split(argument) if not p.startswith("--")]
        sources += parts[:-1]  # the last is the destination
    return sources


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def test_the_base_image_is_a_pinned_slim_python_3_14():
    (base,) = _all("FROM")  # one stage
    image = _arg_defaults().get(base.strip("${}"), base) if base.startswith("$") else base
    assert re.fullmatch(r"python:3\.14\.\d+-slim-[a-z]+(@sha256:[0-9a-f]{64})?", image), (
        f"{image}: pin the patch version and the Debian release (a digest is better still), never :latest")


def test_the_gateway_runs_as_a_user_that_is_not_root():
    users = _all("USER")
    assert users, "no USER: the gateway would run as root"
    keywords = [i.keyword for i in INSTRUCTIONS]
    last_user = len(keywords) - 1 - keywords[::-1].index("USER")
    assert "RUN" not in keywords[last_user:], "every RUN comes before the switch to the gateway's user"
    uid, _, gid = users[-1].partition(":")
    # By number: Kubernetes' runAsNonRoot can only check a numeric user.
    assert uid.isdigit() and int(uid) != 0, f"USER {users[-1]}: a numeric user other than root"
    assert not gid or (gid.isdigit() and int(gid) != 0), f"USER {users[-1]}: a numeric group other than root"


def test_only_the_runtime_lock_is_installed_and_every_file_is_checked_against_its_hash():
    installs = [run for run in _all("RUN") if "pip install" in run]
    assert len(installs) == 1, f"one pip install, from the lock: {installs}"
    (install,) = installs
    assert "--require-hashes" in install and "-r requirements.lock" in install, install
    # Wheels only: no package's build code runs in the image, and the slim base has no compiler.
    assert "--only-binary=:all:" in install, install
    text = (REPO / "Dockerfile").read_text()
    assert "requirements-dev" not in text and "requirements-lint" not in text, "no test or lint tools in the image"


def test_only_the_app_and_the_lock_are_copied_in():
    assert sorted(_copy_sources()) == ["app/", "requirements.lock"], _copy_sources()
    assert not _all("ADD"), "ADD can fetch URLs and unpack archives: COPY only"


def test_the_build_context_leaves_out_everything_the_image_does_not_copy():
    rules = dockerignore_rules()
    # Ignore everything first, then let in only what COPY takes: a local .env, key
    # store, outbox or virtualenv never reaches the builder.
    assert rules[0] == "*", rules
    let_in = sorted(rule[1:] for rule in rules if rule.startswith("!"))
    assert let_in == sorted(_copy_sources()), (let_in, _copy_sources())


def test_the_files_the_gateway_writes_are_in_a_directory_its_user_owns():
    env = _env()
    uid = _all("USER")[-1].partition(":")[0]
    owned = [run for run in _all("RUN") if f"--owner={uid}" in run]
    # The app's defaults are relative (.inferroute/... under WORKDIR /app), and /app
    # belongs to root: there the outbox could not keep a row while Postgres is away.
    for setting in ("INFERROUTE_USAGE_OUTBOX_PATH", "INFERROUTE_KEY_STORE_PATH"):
        path = env.get(setting, "")
        assert path.startswith("/"), f"{setting} must be an absolute path the image provides, not {path!r}"
        directory = posixpath.dirname(path)
        assert any(directory in run.split() for run in owned), (
            f"{setting}'s directory {directory} is not created owned by {uid}")


def test_the_image_checks_its_own_health_with_the_entrypoint():
    assert healthcheck_argv() == ["python", "-m", "app.serve", "--health"]
    check = _all("HEALTHCHECK")[0]
    for option in ("--interval=", "--timeout=", "--start-period=", "--retries="):
        assert option in check, f"HEALTHCHECK sets {option[2:-1]}"


def test_the_production_entrypoint_is_pid_1():
    (cmd,) = _all("CMD")
    # Exec form: python receives SIGTERM itself, where `sh -c` would not pass it on.
    assert exec_form(cmd) == ["python", "-m", "app.serve"], cmd
    assert not _all("ENTRYPOINT"), "nothing wraps the entrypoint"
    assert _all("STOPSIGNAL") in ([], ["SIGTERM"]), "app/serve.py drains on SIGTERM"
    assert "server.py" not in " ".join(i.arguments for i in INSTRUCTIONS), "server.py is the development server"


def test_the_gateway_listens_on_the_port_it_exposes():
    env = _env()
    assert env.get("INFERROUTE_GATEWAY_HOST") == "0.0.0.0"
    assert _all("EXPOSE") == [env.get("INFERROUTE_GATEWAY_PORT")]


def _imports_of_the_app() -> dict[str, set[str]]:
    """Each top-level module the app imports (absolute imports), with the files importing it."""
    found: dict[str, set[str]] = {}
    for path in sorted((REPO / "app").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                found.setdefault(name.split(".")[0], set()).add(str(path.relative_to(REPO)))
    return found


def test_everything_the_app_imports_is_in_the_image():
    """Only app/ and requirements.lock go in: an import of tests/, server.py or a dev-only package fails there."""
    pinned = {_normalized(m[1]) for m in re.finditer(r"^([A-Za-z0-9_.\-]+)==", (REPO / "requirements.lock").read_text(),
                                                    re.M)}
    distributions = packages_distributions()
    missing = {}
    for module, files in _imports_of_the_app().items():
        if module == "app" or module in sys.stdlib_module_names:
            continue
        if not any(_normalized(d) in pinned for d in distributions.get(module, [])):
            missing[module] = sorted(files)
    assert not missing, f"imported by the app but not in requirements.lock (or not a package): {missing}"


def test_the_image_keeps_its_keys_in_postgres():
    # It binds 0.0.0.0, where the JSON key store is refused (app/auth/setup.py): every container shares Postgres.
    assert _env().get("INFERROUTE_KEY_STORE") == "postgres"
