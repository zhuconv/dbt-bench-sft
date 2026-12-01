#!/usr/bin/env python3
"""Hugging Face dataset -> samples.jsonl for convert.py, as build_sft_samples_v1.py wrote it.

    python sft/fetch_samples.py -o work/samples.jsonl              # the 218 lora-rs-v1 samples
    python sft/fetch_samples.py -o work/smoke.jsonl --limit 3      # streams only the first rows
    python sft/fetch_samples.py -o work/samples.jsonl --jsonl <a local copy of data/samples.jsonl>

The dataset lanczos/dbt-bench-train-rollouts-v1 (data/samples.jsonl) holds every sample of the 784
runs with their labels. This script keeps the rows with in_lora_rs_v1 true, gives them back the two
label fields the builder wrote (it ran with --label joint_after: label_field "joint_after", label =
the dataset's kept_label), drops the dataset-only fields, and writes the rows in the order of the
lora-rs-v1 training file (train/lora-rs-v1/sample-order.txt). The order matters: train.py shuffles
row indices with a fixed seed, so another order gives other batches.

The dataset is private for now: log in (`hf auth login`) or set HF_TOKEN.
"""
import argparse, collections, hashlib, json, os, sys

REPO = "lanczos/dbt-bench-train-rollouts-v1"
FILE = "data/samples.jsonl"
ORDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                     "train", "lora-rs-v1", "sample-order.txt")
# the keys build_sft_samples_v1.py writes (without --render), in its order
FIELDS = ["campaign", "task_key", "task_version", "bench", "attempt", "trial_name", "segment",
          "n_segments", "label_field", "label", "native", "joint_after", "joint_strict",
          "turns_in_segment", "dropped", "messages", "tools", "final_assistant", "target_text"]


def sample_id(s):
    return f"{s['trial_name']}#seg{s['segment']}"      # the id convert.py gives a row


def lines(a):
    """Yield the raw lines of data/samples.jsonl."""
    if a.jsonl:
        with open(a.jsonl, "rb") as f:
            yield from f
    elif a.limit:
        from huggingface_hub import HfFileSystem      # reads only as far as needed
        with HfFileSystem().open(f"datasets/{a.repo}@{a.revision}/{FILE}", "rb") as f:
            yield from f
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(a.repo, FILE, repo_type="dataset", revision=a.revision)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        print(f"{FILE}: {path}\n  sha256 {h.hexdigest()}", file=sys.stderr)
        with open(path, "rb") as f:
            yield from f


def to_builder_row(s):
    out = dict(s, label_field="joint_after", label=s["kept_label"])
    return {k: out.get(k) for k in FIELDS}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--jsonl", help="read a local copy of data/samples.jsonl instead of the Hub")
    ap.add_argument("--limit", type=int, help="stop after this many training samples (file order)")
    ap.add_argument("--order", default=ORDER, help="sample ids in training order")
    a = ap.parse_args()

    rows, n_read = [], 0
    for line in lines(a):
        n_read += 1
        s = json.loads(line)
        if not s.get("in_lora_rs_v1"):
            continue
        rows.append(to_builder_row(s))
        if a.limit and len(rows) >= a.limit:
            break

    order = [l.strip() for l in open(a.order) if l.strip()]
    ids = [sample_id(r) for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit("duplicate sample ids in the dataset")
    if a.limit:
        note = "file order (a partial set cannot be put in training order)"
    else:
        if set(ids) != set(order) or len(ids) != len(order):
            sys.exit(f"the dataset's lora-rs-v1 samples ({len(ids)}) do not match {a.order} "
                     f"({len(order)}): {sorted(set(ids) ^ set(order))[:5]}")
        pos = {sid: i for i, sid in enumerate(order)}
        rows.sort(key=lambda r: pos[sample_id(r)])
        note = "training order"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = collections.Counter(r["bench"] for r in rows)
    print(json.dumps({"rows_read": n_read, "samples_written": len(rows), "by_bench": dict(by),
                      "order": note, "out": a.out}, indent=1))


if __name__ == "__main__":
    main()
