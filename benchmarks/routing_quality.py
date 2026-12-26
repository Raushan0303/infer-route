"""Does complexity routing save money WITHOUT losing answer quality?

benchmarks/routing_cost.py estimates cost only ("answer quality is NOT
measured"). This benchmark measures both, on questions whose answers can be
checked exactly, so no LLM judge is needed:

  * GSM8K (grade-school math, numeric answer): the harder half of the mix
  * MMLU (multiple choice, A-D): mixed difficulty across 57 subjects

A fixed-seed sample (default 150 + 150) is answered three ways:

  always-cheap   every question to the cheap model
  always-strong  every question to the strong model
  routed         every question through InferRoute with model="auto"

and reports exact-match accuracy with a Wilson 95% interval, total cost
(from the token usage each API returned), and the routed mix. Turn the
gateway's response cache OFF for this run, or cached answers will be free.

The two fixed arms must be the models the gateway can actually route to,
or the comparison is meaningless. With the providers main.py registers
(OpenAI key + Groq key, no Anthropic key) those are:

    cheap tier     openai / gpt-4o-mini
    standard tier  groq   / llama-3.3-70b-versatile   (strongest tier present)

Run the gateway with the response cache, A/B experiments and shadow traffic
OFF (A/B pins half the tenants to one provider regardless of complexity),
and vLLM pointed at a closed port so it is marked unhealthy:

    INFERROUTE_CACHE_ENABLED=false INFERROUTE_EXPERIMENTS_ENABLED=false \
    INFERROUTE_SHADOW_TRAFFIC_ENABLED=false INFERROUTE_TRACING_ENABLED=false \
    INFERROUTE_VLLM_BASE_URL=http://127.0.0.1:9/v1 \
        uvicorn app.main:app --port 8070
    python -m benchmarks.routing_quality \
        --cheap  https://api.openai.com/v1      gpt-4o-mini             INFERROUTE_OPENAI_API_KEY \
        --strong https://api.groq.com/openai/v1 llama-3.3-70b-versatile INFERROUTE_GROQ_API_KEY \
        --gateway http://127.0.0.1:8070/v1 --n-gsm8k 250 --n-mmlu 250

The headline is the PAIRED difference: every question is answered by every
arm, so "routed minus strong" is computed per question and bootstrapped.
That interval is much tighter than comparing two separate Wilson intervals.

The run also says which tier "medium" prompts should go to
(INFERROUTE_ROUTING_MEDIUM_TIER): the cheap tier passes when strong minus
cheap, paired, has a 95% upper bound of at most --margin-pts points.
Pairs use only questions both arms answered; when the cheap or strong arm
left any unanswered (a failed call, the cost cap) there is no verdict
(cheapest_passing null), and a run with any unanswered question exits 1.

The recorded run (Claude Haiku 5.5 as cheap, Sonnet 5.5 as strong) and its
rerun are scripted in benchmarks/rerun_routing_quality.sh, which starts the
gateway with the Claude pair and runs this with a cost cap.

--max-cost-usd stops new calls once the arms together have spent that much
(by each reply's tokens at list prices); calls already in flight finish, so
the total can pass it by at most --concurrency calls.

This calls paid APIs. Writes benchmarks/results/routing_quality.json, or, when any
question went unanswered, routing_quality.incomplete.json (and exits 1).
"""
import argparse
import asyncio
import json
import math
import os
import pathlib
import random
import re
import sys

import httpx

from app.routing.cost import compute_call_cost
from app.routing.pricing import prices_for

HERE = pathlib.Path(__file__).parent
GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
MMLU_ROWS_URL = "https://datasets-server.huggingface.co/rows"
LETTERS = "ABCD"

GSM8K_PROMPT = ("Solve the problem. Show brief working, then end with a final line "
                "'Answer: <number>'.\n\nProblem: {q}")
MMLU_PROMPT = ("Answer the multiple-choice question. Reply with a final line 'Answer: <letter>'.\n\n"
               "{q}\n\nA. {a}\nB. {b}\nC. {c}\nD. {d}")


# --- scoring (unit-tested in tests/evals/test_routing_quality.py) -------------

_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def normalize_number(text: str) -> str | None:
    text = text.replace(",", "").replace("$", "").strip()
    try:
        value = float(text)
    except ValueError:
        return None
    return str(int(value)) if value == int(value) else str(value)


def gsm8k_reference(answer_field: str) -> str:
    return normalize_number(answer_field.split("####")[-1])


def extract_number(response: str) -> str | None:
    """The number after the last 'Answer:', else the last number in the text."""
    tagged = re.findall(rf"answer\s*[:=]\s*\$?\s*({_NUM})", response, flags=re.IGNORECASE)
    found = tagged or re.findall(_NUM, response)
    return normalize_number(found[-1]) if found else None


def extract_letter(response: str) -> str | None:
    """The letter after the last 'Answer:', else a lone A-D, else None."""
    tagged = re.findall(r"answer\s*[:=]?\s*\(?([ABCD])\b", response, flags=re.IGNORECASE)
    if tagged:
        return tagged[-1].upper()
    lone = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", response)
    return lone[-1] if lone else None


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (better than p ± z·se near 0 or 1)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# --- data -------------------------------------------------------------------------

async def load_items(n_gsm8k: int, n_mmlu: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as c:
        gsm = [json.loads(line) for line in (await c.get(GSM8K_URL)).text.splitlines() if line.strip()]
        mmlu = await _sample_mmlu(c, n_mmlu, rng)
    items = [{"source": "gsm8k", "prompt": GSM8K_PROMPT.format(q=x["question"]),
              "answer": gsm8k_reference(x["answer"])} for x in rng.sample(gsm, n_gsm8k)]
    items += [{"source": "mmlu", "subject": x["subject"],
               "prompt": MMLU_PROMPT.format(q=x["question"], a=x["choices"][0], b=x["choices"][1],
                                            c=x["choices"][2], d=x["choices"][3]),
               "answer": LETTERS[x["answer"]]} for x in mmlu]
    for i, item in enumerate(items):
        item["id"] = i
    return items


async def _sample_mmlu(client, n: int, rng: random.Random, page: int = 100,
                       per_page: int = 5) -> list[dict]:
    """n rows spread over the WHOLE MMLU test split.

    The "all" config is sorted by subject, so reading the first pages would
    give only the first few subjects alphabetically. Instead read pages at
    random offsets and keep a few rows from each.
    """
    params = {"dataset": "cais/mmlu", "config": "all", "split": "test"}
    first = (await client.get(MMLU_ROWS_URL, params={**params, "offset": 0, "length": 1})).json()
    total = first["num_rows_total"]
    pages = sorted(rng.sample(range(0, total - page, page), k=-(-n // per_page)))
    rows: list[dict] = []
    for offset in pages:
        r = await _get_with_backoff(client, MMLU_ROWS_URL, {**params, "offset": offset, "length": page})
        page_rows = [x["row"] for x in r.json()["rows"]]
        rows += rng.sample(page_rows, min(per_page, len(page_rows)))
    return rows[:n]


async def _get_with_backoff(client, url: str, params: dict, tries: int = 6):
    """GET that waits and retries on 429 (the HF rows endpoint rate-limits bursts)."""
    delay = 2.0
    for attempt in range(tries):
        r = await client.get(url, params=params)
        if getattr(r, "status_code", 200) != 429 or attempt == tries - 1:
            r.raise_for_status()
            return r
        await asyncio.sleep(delay)
        delay *= 2


def paired_diff_ci(a: dict[int, bool], b: dict[int, bool], n_boot: int = 10_000,
                   seed: int = 0) -> dict:
    """Accuracy of a minus accuracy of b on the SAME questions, with a 95%
    percentile-bootstrap interval (resampling questions, keeping pairs)."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"n": 0, "diff_pts": None, "ci95_pts": [None, None]}
    d = [int(a[i]) - int(b[i]) for i in ids]
    rng = random.Random(seed)
    n = len(d)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    return {"n": n, "diff_pts": round(100 * sum(d) / n, 2),
            "ci95_pts": [round(100 * lo, 2), round(100 * hi, 2)]}


def is_correct(item: dict, response: str) -> bool:
    if item["source"] == "gsm8k":
        return extract_number(response) == item["answer"]
    return extract_letter(response) == item["answer"]


# --- runs ---------------------------------------------------------------------------

MAX_TOKENS = 4096  # current Claude models think before answering; 512 cut answers off


async def ask(client, url, model, key, prompt, gateway_key=None):
    """OpenAI-compatible call: the gateway, or an OpenAI-compatible provider."""
    headers = {"Authorization": f"Bearer {key or gateway_key}"}
    r = await client.post(f"{url.rstrip('/')}/chat/completions", headers=headers, json={
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": MAX_TOKENS})
    r.raise_for_status()
    return r.json()


_anthropic_adapters: dict = {}


async def ask_anthropic(url, model, key, prompt):
    """A fixed Claude arm through InferRoute's own Anthropic adapter, so the
    request is byte-for-byte what the gateway sends for the routed arm."""
    from app.adapters.anthropic import AnthropicAdapter
    from app.gateway.models import InferRouteMessage, InferRouteRequest
    if model not in _anthropic_adapters:
        _anthropic_adapters[model] = AnthropicAdapter(base_url=url, api_key=key, model=model,
                                                      read_timeout=300)
    resp = await _anthropic_adapters[model].complete(InferRouteRequest(
        model=model, temperature=0, max_tokens=MAX_TOKENS,
        messages=[InferRouteMessage(role="user", content=prompt)]))
    return {"choices": [{"message": {"content": resp.content}}],
            "usage": {"prompt_tokens": resp.usage.input_tokens,
                      "completion_tokens": resp.usage.output_tokens}}


class CostCap:
    """What the run has spent across its arms, and whether it may make another call."""

    def __init__(self, limit_usd: float | None):
        self.limit_usd = limit_usd
        self.spent_usd = 0.0

    @property
    def reached(self) -> bool:
        return self.limit_usd is not None and self.spent_usd >= self.limit_usd

    def add(self, cost_usd: float | None) -> None:
        self.spent_usd += cost_usd or 0.0


async def run_arm(name, items, url, model, key, concurrency, routed=False, gateway_key=None, cap=None):
    sem = asyncio.Semaphore(concurrency)
    rows = []
    cap = cap or CostCap(None)
    async with httpx.AsyncClient(timeout=300) as client:
        async def one(item):
            async with sem:
                if cap.reached:
                    rows.append({"id": item["id"], "source": item["source"], "correct": False,
                                 "error": f"cost cap ${cap.limit_usd:.2f} reached", "cost": 0.0})
                    return
                try:
                    if not routed and "anthropic.com" in url:
                        data = await ask_anthropic(url, model, key, item["prompt"])
                    else:
                        data = await ask(client, url, model, None if routed else key, item["prompt"], gateway_key)
                except Exception as e:
                    rows.append({"id": item["id"], "source": item["source"], "correct": False,
                                 "error": str(e)[:200], "cost": 0.0})
                    return
                text = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage", {})
                if routed:
                    cost = data.get("cost_usd", 0.0)
                    served_by = data.get("x_routing", {}).get("model", "")
                else:
                    cin, cout = prices_for(model)
                    cost = compute_call_cost(cin, cout, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
                    served_by = model
                cap.add(cost)
                rows.append({"id": item["id"], "source": item["source"], "correct": is_correct(item, text),
                             "cost": cost, "model": served_by})
        await asyncio.gather(*(one(it) for it in items))

    def summary(subset):
        k, n = sum(r["correct"] for r in subset), len(subset)
        lo, hi = wilson_interval(k, n)
        return {"n": n, "accuracy": round(k / n, 4) if n else None,
                "ci95": [round(lo, 4), round(hi, 4)],
                "cost_usd": round(sum(r["cost"] for r in subset), 6),
                "errors": sum(1 for r in subset if "error" in r)}

    out = {"all": summary(rows),
           "gsm8k": summary([r for r in rows if r["source"] == "gsm8k"]),
           "mmlu": summary([r for r in rows if r["source"] == "mmlu"])}
    if routed:
        mix = {}
        for r in rows:
            mix[r.get("model", "")] = mix.get(r.get("model", ""), 0) + 1
        out["routed_mix"] = mix
    # Only the questions this arm answered: a failed call or one the cost cap
    # skipped is not a wrong answer, and scored as one it made a capped strong
    # arm look 90 points worse than the cheap one.
    out["per_item"] = {r["id"]: r["correct"] for r in rows if "error" not in r}
    print(name, json.dumps(out["all"]))
    return out


def cheapest_passing_tier(strong_minus_cheap: dict, margin_pts: float) -> str:
    """The tier "medium" prompts should go to, by this run's own data.

    "cheap" when the strong model's paired lead over the cheap one is, at the
    95% upper bound, at most margin_pts points; otherwise "premium" (the
    strong arm is the premium tier). No data is no pass.
    """
    upper = (strong_minus_cheap.get("ci95_pts") or [None, None])[1]
    return "cheap" if upper is not None and upper <= margin_pts else "premium"


def medium_tier_verdict(cheap: dict, strong: dict, strong_minus_cheap: dict, margin_pts: float) -> dict:
    """The medium-tier verdict, or none when the cheap or strong arm left questions unanswered.

    A verdict is the evidence the owner confirms INFERROUTE_ROUTING_MEDIUM_TIER
    with, so it is given only on the full set: questions one arm failed
    (a 429, the cost cap) are often not a random sample of the rest.
    """
    unanswered = {name: arm["all"]["errors"] for name, arm in (("cheap", cheap), ("strong", strong))
                  if arm["all"]["errors"]}
    verdict: dict = {"margin_pts": margin_pts, "cheapest_passing": None}
    if unanswered:
        verdict["inconclusive"] = f"unanswered questions by arm: {unanswered}; rerun for a verdict"
    else:
        verdict["cheapest_passing"] = cheapest_passing_tier(strong_minus_cheap, margin_pts)
    return verdict


def results_path(incomplete: bool) -> pathlib.Path:
    """Where this run's results go.

    The recorded run is evidence for the README and the medium-tier setting, so
    a run that left questions unanswered (a 429, the cost cap) must not replace
    it; it goes beside it for whoever debugs the run.
    """
    name = "routing_quality.incomplete.json" if incomplete else "routing_quality.json"
    return HERE / "results" / name


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cheap", nargs=3, metavar=("BASE_URL", "MODEL", "KEY_ENV"), required=True)
    ap.add_argument("--strong", nargs=3, metavar=("BASE_URL", "MODEL", "KEY_ENV"), required=True)
    ap.add_argument("--gateway", required=True, help="InferRoute base URL, e.g. http://127.0.0.1:8070/v1")
    ap.add_argument("--gateway-key", default="routing-quality-bench")
    ap.add_argument("--n-gsm8k", type=int, default=250)
    ap.add_argument("--n-mmlu", type=int, default=250)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-cost-usd", type=float, default=None,
                    help="stop new calls once the arms together have spent this much")
    ap.add_argument("--margin-pts", type=float, default=2.0,
                    help="how far behind strong (95%% upper bound, points) the cheap tier may be and still pass")
    args = ap.parse_args()

    cap = CostCap(args.max_cost_usd)
    items = await load_items(args.n_gsm8k, args.n_mmlu, args.seed)
    cheap = await run_arm("always-cheap", items, args.cheap[0], args.cheap[1],
                          os.environ[args.cheap[2]], args.concurrency, cap=cap)
    strong = await run_arm("always-strong", items, args.strong[0], args.strong[1],
                           os.environ[args.strong[2]], args.concurrency, cap=cap)
    routed = await run_arm("routed", items, args.gateway, "auto", None, args.concurrency,
                           routed=True, gateway_key=args.gateway_key, cap=cap)

    result = {"items": len(items), "seed": args.seed,
              "models": {"cheap": args.cheap[1], "strong": args.strong[1]},
              "always_cheap": cheap, "always_strong": strong, "routed": routed,
              "routed_saving_vs_strong_pct": round(
                  100 * (1 - routed["all"]["cost_usd"] / strong["all"]["cost_usd"]), 1)
              if strong["all"]["cost_usd"] else None,
              "routed_minus_strong": paired_diff_ci(routed["per_item"], strong["per_item"]),
              "routed_minus_cheap": paired_diff_ci(routed["per_item"], cheap["per_item"]),
              "strong_minus_cheap": paired_diff_ci(strong["per_item"], cheap["per_item"]),
              "max_cost_usd": args.max_cost_usd, "spent_usd": round(cap.spent_usd, 6)}
    result["medium_tier"] = medium_tier_verdict(cheap, strong, result["strong_minus_cheap"], args.margin_pts)
    incomplete = any(arm["all"]["errors"] for arm in (cheap, strong, routed))
    for arm in (cheap, strong, routed):
        arm.pop("per_item")
    print("routed - strong:", result["routed_minus_strong"])
    print("routed - cheap: ", result["routed_minus_cheap"])
    print("strong - cheap: ", result["strong_minus_cheap"])
    print("medium tier:    ", result["medium_tier"], f"(spent ${cap.spent_usd:.4f})")
    out = results_path(incomplete)
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")
    if incomplete:
        print("INCOMPLETE: some questions went unanswered (see each arm's errors); the run is not evidence,"
              " so the recorded results file was left as it was")
    return 1 if incomplete else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
