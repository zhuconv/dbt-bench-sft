#!/usr/bin/env python3
"""Check that a running vLLM server really applies this adapter.

vLLM accepts an adapter whose tensor names match no module and then serves the base model
unchanged: it still logs "Loaded new LoRA adapter" and prints no warning. This script asks the
server for the log-probability of every token of a fixed prompt under the base name and under
the adapter name, and fails if the two are identical.

Start the server with eval/serve_vllm.sh first. Standard library only.

    python eval/check_vllm_adapter.py --port 8000
"""
import argparse
import json
import sys
import urllib.request

PROMPT = """You are working in a dbt project that models a subscription business.
The staging model stg_subscriptions has one row per subscription with columns
subscription_id, customer_id, plan_id, started_at, cancelled_at and monthly_amount.

Task: add a model fct_monthly_recurring_revenue with one row per customer and calendar month,
from the month a subscription starts to the month before it is cancelled. Columns:
customer_id, month (DATE, first day of the month), mrr (sum of monthly_amount), and
active_subscriptions. Add not_null and unique tests on (customer_id, month).

I will start by reading the existing models and the project configuration.
"""


def post(port, path, body, timeout=900):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def token_logprobs(port, model, ids):
    """log P(token_i | tokens before it) for i >= 1, from the server's prompt_logprobs."""
    r = post(port, "/v1/completions", {
        "model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
        "prompt_logprobs": 0,
    })
    entries = r["choices"][0].get("prompt_logprobs")
    if entries is None:
        sys.exit("the server returned no prompt_logprobs")
    out, missing = [], 0
    for i, entry in enumerate(entries):
        if entry is None:          # position 0 has nothing to condition on
            continue
        e = entry.get(str(ids[i]))
        if e is None:              # only the top token came back for this position
            missing += 1
            e = next(iter(entry.values()))
        out.append(e["logprob"])
    return out, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--base", default="qwen3.6-35b-a3b-base", help="served name of the base model")
    ap.add_argument("--lora", default="qwen3.6-35b-a3b", help="served name of the adapter")
    a = ap.parse_args()

    names = [m["id"] for m in json.loads(urllib.request.urlopen(
        f"http://127.0.0.1:{a.port}/v1/models", timeout=60).read())["data"]]
    for n in (a.base, a.lora):
        if n not in names:
            sys.exit(f"the server does not serve {n!r}; it serves {names}")

    ids = post(a.port, "/tokenize", {"model": a.base, "prompt": PROMPT})["tokens"]
    base, mb = token_logprobs(a.port, a.base, ids)
    lora, ml = token_logprobs(a.port, a.lora, ids)
    diffs = [abs(x - y) for x, y in zip(base, lora)]
    print(f"tokens {len(ids)}  sum logp: base {sum(base):.2f}, adapter {sum(lora):.2f}  "
          f"mean |diff| {sum(diffs) / len(diffs):.4f}  max |diff| {max(diffs):.3f}")
    if mb or ml:
        print(f"note: {mb + ml} positions came back without the prompt token's own log-prob")
    if max(diffs) == 0.0:
        print("FAIL: base and adapter give identical log-probs, so the adapter is not applied. "
              "Serve the vllm/ folder of the adapter repo, not its root.")
        sys.exit(1)
    print("OK: the adapter changes the model's log-probs")


if __name__ == "__main__":
    main()
