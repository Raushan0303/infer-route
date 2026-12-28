#!/usr/bin/env bash
# Builds the production image and proves it runs: the CI job `image`, and `make smoke-image` here.
#
#   ops/smoke_image.sh            needs docker (with compose v2), curl and python3; costs nothing
#
# 1. builds the Dockerfile with this commit in it;
# 2. starts ops/deploy/compose.yml's gateway, with the Redis servers and the Postgres that file
#    names, and a fake provider (ops/smoke/), under a compose project of its own;
# 3. waits until /v1/health/ready answers 200 and the image's own HEALTHCHECK says healthy;
# 4. makes a tenant's key through the admin API and one chat with it, and reads the build it runs;
# 5. sends SIGTERM while a slow chat is in flight, one that ends only after the drain: that chat must
#    still be answered, the process must end by itself inside its grace period, and both calls must be
#    in usage_log.
#
# It removes the containers, volumes and network of its own project whatever happens, and touches no
# other. SMOKE_IMAGE names the image it builds (inferroute:smoke); SMOKE_SKIP_BUILD=1 tests one that
# is already there.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image="${SMOKE_IMAGE:-inferroute:smoke}"
project="inferroute-smoke-$$"
commit="$(git -C "$repo" rev-parse HEAD)"
ready_within_s="${SMOKE_READY_WITHIN_S:-120}"
work="$(mktemp -d)"
chmod 700 "$work"

compose() {
    docker compose --project-name "$project" --env-file "$work/deploy" \
        -f "$repo/ops/deploy/compose.yml" -f "$repo/ops/smoke/compose.yml" "$@"
}

say() { printf '== %s\n' "$*"; }

fail() {
    printf 'FAILED: %s\n' "$*" >&2
    exit 1
}

clean_up() {
    status=$?
    trap - EXIT
    if [ -f "$work/started" ]; then
        if [ "$status" -ne 0 ]; then
            printf -- '-- the last lines of each container\n' >&2
            compose logs --no-color --tail 60 >&2 || true
        fi
        compose down --volumes --remove-orphans --timeout 10 >/dev/null 2>&1 \
            || printf 'could not remove the compose project %s: remove it by hand\n' "$project" >&2
    fi
    rm -rf "$work"
    exit "$status"
}
trap clean_up EXIT

# field NAME: the value at that dotted path of the JSON on stdin, or an error naming what came instead.
field() {
    python3 -c '
import json, sys
text = sys.stdin.read()
try:
    value = json.loads(text)
    for name in sys.argv[1].split("."):
        value = value[int(name)] if name.isdigit() else value[name]
except (ValueError, KeyError, IndexError, TypeError):
    sys.exit(f"no {sys.argv[1]} in: {text[:500]}")
print(value)' "$1"
}

# until_true SECONDS WHAT COMMAND...: runs COMMAND each half second until it succeeds.
until_true() {
    local within_s="$1" what="$2" deadline
    shift 2
    deadline=$((SECONDS + within_s))
    until "$@"; do
        [ "$SECONDS" -lt "$deadline" ] || fail "$what: not within $within_s s"
        [ -z "$(compose ps --all --quiet --status exited gateway)" ] || fail "$what: the gateway exited"
        sleep 0.5
    done
}

is_ready() { curl -fsS --max-time 5 -o /dev/null "$url/v1/health/ready" 2>/dev/null; }
is_healthy() { [ "$(docker inspect --format '{{.State.Health.Status}}' "$container")" = healthy ]; }
# grep reads to the end (no -q): one that stops early breaks curl's pipe, which pipefail calls a failure.
has_a_call_in_flight() { scrape | grep -E '^inferroute_gateway_calls_in_flight [1-9]' >/dev/null; }
scrape() { curl -fsS --max-time 5 -H "Authorization: Bearer $admin_token" "$url/metrics"; }

# chat CONTENT: the reply's JSON.
chat() {
    curl -fsS --max-time 60 "$url/v1/chat/completions" -H "Authorization: Bearer $key" \
        -H 'content-type: application/json' \
        -d "{\"model\": \"llama-3.3-70b-versatile\", \"max_tokens\": 50, \"messages\": [{\"role\": \"user\", \"content\": \"$1\"}]}"
}

secret() { python3 -c 'import secrets; print(secrets.token_hex(32))'; }

if [ "${SMOKE_SKIP_BUILD:-}" != 1 ]; then
    say "build $image at $commit"
    docker build --build-arg "BUILD_COMMIT=$commit" --tag "$image" "$repo"
fi

# Secrets made for this run, in files only this user can read, gone with it.
admin_token="$(secret)"
umask 077
cat > "$work/gateway" <<EOF
INFERROUTE_ADMIN_TOKEN=$admin_token
INFERROUTE_TENANT_ID_SECRET=$(secret)
EOF
cat > "$work/deploy" <<EOF
GATEWAY_IMAGE=$image
GATEWAY_ENV_FILE=$work/gateway
GATEWAY_PORT=
POSTGRES_PASSWORD=$(secret)
REDIS_PASSWORD=$(secret)
METRICS_TOKEN_FILE=/dev/null
GRAFANA_ADMIN_PASSWORD=$(secret)
SMOKE_DIR=$repo/ops/smoke
EOF

say "start the gateway, its stores and a fake provider"
touch "$work/started"
compose up --detach gateway
container="$(compose ps --all --quiet gateway)"
url="http://$(compose port gateway 8070)"
until_true "$ready_within_s" "/v1/health/ready" is_ready
until_true 60 "the image's HEALTHCHECK" is_healthy

say "one chat"
key="$(curl -fsS --max-time 10 "$url/v1/admin/keys" -H "Authorization: Bearer $admin_token" \
    -H 'content-type: application/json' -d '{"tenant": "smoke", "name": "smoke"}' | field key)"
answer="$(chat hello | field choices.0.message.content)"
[ "$answer" = ok ] || fail "the chat answered '$answer', not the fake provider's 'ok'"
if [ "${SMOKE_SKIP_BUILD:-}" != 1 ]; then
    scrape | grep "^inferroute_build_info{.*commit=\"$commit\"" >/dev/null \
        || fail "inferroute_build_info does not name the commit $commit"
fi

say "SIGTERM while a chat is in flight"
chat slow > "$work/slow" &
slow=$!
until_true 20 "the slow chat to be in flight" has_a_call_in_flight
began=$SECONDS
compose stop gateway  # SIGTERM, then SIGKILL only once stop_grace_period (75 s) has passed
wait "$slow" || fail "the chat in flight at SIGTERM was cut off"
[ "$(field choices.0.message.content < "$work/slow")" = ok ] || fail "the chat in flight got a wrong answer"
code="$(docker inspect --format '{{.State.ExitCode}}' "$container")"
# 137 is SIGKILL: the grace period ran out. 143 is a clean stop too: uvicorn ends by raising the
# signal it was sent, which PID 1 of a container ignores and any other process dies of.
case "$code" in
    0 | 143) ;;
    *) fail "the gateway ended with $code, not by itself" ;;
esac
echo "ended with $code in $((SECONDS - began)) s"

rows="$(compose exec -T postgres psql -U postgres -d inferroute -Atc \
    "SELECT count(*) FROM usage_log WHERE cost_usd > 0")"
[ "$rows" = 2 ] || fail "usage_log has $rows billed calls, not 2"

say "the image works"
