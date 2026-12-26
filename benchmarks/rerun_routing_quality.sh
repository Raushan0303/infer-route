#!/usr/bin/env bash
# PAID. Reruns the routing-quality eval (benchmarks/routing_quality.py) after package 20:
# "auto" now sends "medium" prompts to INFERROUTE_ROUTING_MEDIUM_TIER (default cheap).
#
# Three arms over the same 500 questions (250 GSM8K + 250 MMLU, seed 7, as the recorded run):
# always Claude Haiku 5.5, always Claude Sonnet 5.5, and "auto" through a local gateway that
# has exactly that pair (Sonnet premium, Haiku cheap). The recorded run cost $0.076 + $0.995 +
# $0.996; with medium on the cheap tier the routed arm should cost near the Haiku arm, so
# about $1.2-1.5 in all. New calls stop once $2.50 is spent (MAX_COST_USD); calls in flight
# finish, so the total can pass it by at most 8 calls (--concurrency), well under $0.50.
#
# The exact command, from the repo root, with the key in the environment (never in a file):
#
#     INFERROUTE_ANTHROPIC_API_KEY=<key> benchmarks/rerun_routing_quality.sh
#
# It writes benchmarks/results/routing_quality.json (commit it with the README number) and
# prints "medium tier: {... 'cheapest_passing': ...}", the tier the setting should keep. When
# any question went unanswered (a failed call, the cap) the verdict is null, it exits 1, and
# the run goes to routing_quality.incomplete.json instead: the recorded run stays as it was.
# On every exit it prints the gateway's log path, which a failed run (429s, 503s) needs most.
# The eval also downloads GSM8K (GitHub) and MMLU (Hugging Face rows API); those are free.
set -euo pipefail

: "${INFERROUTE_ANTHROPIC_API_KEY:?export INFERROUTE_ANTHROPIC_API_KEY first}"
PYTHON=${PYTHON:-.venv/bin/python}
PORT=${INFERROUTE_BENCH_PORT:-8079}
MAX_COST_USD=${MAX_COST_USD:-2.50}
LOG=$(mktemp "${TMPDIR:-/tmp}/inferroute-routing-quality.XXXXXX")  # not -t: macOS's ignores TMPDIR

# The gateway: the Claude pair only (empty OpenAI and Groq keys override any .env), vLLM at a
# closed port so it is unhealthy, and nothing that would change or skip calls: no response
# cache (a cached answer is free), no A/B experiments (they pin tenants to one provider), no
# shadow traffic, no tracing, and no budgets or quotas (open mode, this machine only).
env INFERROUTE_AUTH_MODE=open \
    INFERROUTE_ANTHROPIC_MODEL=claude-sonnet-5-5 INFERROUTE_ANTHROPIC_CHEAP_MODEL=claude-haiku-5-5 \
    INFERROUTE_OPENAI_API_KEY= INFERROUTE_GROQ_API_KEY= INFERROUTE_VLLM_BASE_URL=http://127.0.0.1:9/v1 \
    INFERROUTE_ROUTING_MEDIUM_TIER="${INFERROUTE_ROUTING_MEDIUM_TIER:-cheap}" \
    INFERROUTE_CACHE_ENABLED=false INFERROUTE_EXPERIMENTS_ENABLED=false \
    INFERROUTE_SHADOW_TRAFFIC_ENABLED=false INFERROUTE_TRACING_ENABLED=false \
    INFERROUTE_BUDGET_ENABLED=false INFERROUTE_QUOTA_ENABLED=false \
    "$PYTHON" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" >"$LOG" 2>&1 &
GATEWAY=$!
# The trap runs on every exit, the eval's exit 1 under set -e included, so the log path is
# never lost; it does not change the script's exit status.
trap 'kill "$GATEWAY" 2>/dev/null || true; echo "gateway log: $LOG" >&2' EXIT

# /v1/health/live, not /v1/health: that one is 503 without Postgres and Redis, which the eval
# does not need (budgets and quotas are off, the rate limit counts in the process, usage rows
# wait in the outbox).
healthy=
for _ in $(seq 60); do
    if curl -fsS --max-time 5 "http://127.0.0.1:$PORT/v1/health/live" >/dev/null 2>&1; then healthy=1; break; fi
    if ! kill -0 "$GATEWAY" 2>/dev/null; then echo "the gateway exited before it was healthy" >&2; exit 1; fi
    sleep 1
done
# The cheap and strong arms call Anthropic directly, so without this they would be paid for
# although the routed arm has no gateway to ask.
if [ -z "$healthy" ]; then
    echo "the gateway was not healthy after 60 tries, so the paid eval was not started" >&2
    exit 1
fi

"$PYTHON" -m benchmarks.routing_quality \
    --cheap https://api.anthropic.com/v1 claude-haiku-5-5 INFERROUTE_ANTHROPIC_API_KEY \
    --strong https://api.anthropic.com/v1 claude-sonnet-5-5 INFERROUTE_ANTHROPIC_API_KEY \
    --gateway "http://127.0.0.1:$PORT/v1" --n-gsm8k 250 --n-mmlu 250 --seed 7 --concurrency 8 \
    --max-cost-usd "$MAX_COST_USD"
