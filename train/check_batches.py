#!/usr/bin/env python3
"""Replay train.py's batch plan on CPU and compare it with a run's metrics.jsonl.

    python train/check_batches.py work/train.jsonl train/lora-rs-v1/metrics.jsonl

train.py shuffles the row indices of train.jsonl with random.Random(seed + epoch) and cuts them
into global batches, so which samples meet in an optimizer step depends only on the rows, their
order and the seed. Each logged step records its number of samples, sequence tokens and loss
tokens; if every step matches, this train.jsonl holds the run's rows, in the run's order, with
the run's tokenization. No GPU, no torch.

The arguments (global_batch, epochs, max_steps, seed, max_len, long_policy, bench) come from the
args.json next to the metrics. This mirrors train.py's load_data / epoch_batches / plan; keep it
in sync if those change.
"""
import argparse, json, math, os, random, sys


def load_rows(path, max_len, long_policy):
    """-> [(n_tokens, n_target_positions)], as train.py's load_data keeps them."""
    out = []
    for line in open(path):
        r = json.loads(line)
        n, spans = len(r["input_ids"]), r["loss_spans"]
        if n > max_len:
            if long_policy == "drop":
                continue
            keep = [[s_, e_] for s_, e_ in spans if e_ <= max_len]
            if not keep:
                continue
            n, spans = keep[-1][1], keep
        pos = {p for s, e in spans for p in range(s, e) if p > 0}   # position 0 has no target
        if not pos:
            continue
        out.append((n, len(pos)))
    return out


def plan_steps(n_rows, rows_len, a):
    gb = a["global_batch"]

    def epoch_batches(ep):
        order = list(range(n_rows))
        random.Random(a["seed"] + ep).shuffle(order)
        if a.get("bench"):
            order.sort(key=lambda i: rows_len[i])
        return [order[i:i + gb] for i in range(0, len(order), gb)]
    spe = len(epoch_batches(0))
    plan = [(ep, bi) for ep in range(math.ceil(a["epochs"])) for bi in range(spe)]
    plan = plan[:round(spe * a["epochs"])]
    total = min(a["max_steps"], len(plan)) if a["max_steps"] > 0 else len(plan)
    cache = {}
    for step in range(total):
        ep, bi = plan[step]
        if ep not in cache:
            cache[ep] = epoch_batches(ep)
        yield step + 1, cache[ep][bi]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("train")
    ap.add_argument("metrics")
    ap.add_argument("--args", help="the run's args.json (default: next to metrics)")
    a = ap.parse_args()
    args = json.load(open(a.args or os.path.join(os.path.dirname(a.metrics), "args.json")))
    rows = load_rows(a.train, args["max_len"], args["long_policy"])
    logged = {m["step"]: m for m in map(json.loads, open(a.metrics))}
    ok = bad = 0
    for step, batch in plan_steps(len(rows), [r[0] for r in rows], args):
        want = (len(batch), sum(rows[i][0] for i in batch), sum(rows[i][1] for i in batch))
        m = logged.get(step)
        got = None if m is None else (m["n_samples"], m["seq_tokens"], m["loss_tokens"])
        if got == want:
            ok += 1
        else:
            bad += 1
            print(f"step {step}: replay (samples, seq_tokens, loss_tokens) = {want}, logged {got}")
    print(f"{len(rows)} rows, {ok + bad} steps replayed: {ok} match the log, {bad} differ"
          + ("" if len(logged) == ok + bad else f" (the log has {len(logged)} steps)"))
    sys.exit(0 if bad == 0 and len(logged) == ok else 1)


if __name__ == "__main__":
    main()
