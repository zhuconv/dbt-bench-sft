#!/usr/bin/env python3
"""All rollouts-train-v1 trials -> SFT samples with their labels, for a shared dataset.

Same conversion as build_sft_samples_v1.py (commit 353e7ce), imported from it, with one
difference: no trial is dropped for its label. Every sample carries the trial's labels, so a
reader can pick the native-filtered set (native == 1) or the lora-rs-v1 training set
(kept_label == 1) and do ablations.

Writes, under --out-dir:
  samples.jsonl   one row per segment (the spec script's fields, plus the label fields below)
  rollouts.jsonl  one row per trial (784), labels and outcome, no host paths
  report.json     counts, skip reasons, and the check against the lora-rs-v1 samples
"""
import argparse, collections, hashlib, importlib.util, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--spec", required=True)
ap.add_argument("--records", required=True)
ap.add_argument("--results-root", required=True)
ap.add_argument("--trained-samples", required=True, help="data/samples.jsonl used for lora-rs-v1")
ap.add_argument("--out-dir", required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("bss", a.spec)
bss = importlib.util.module_from_spec(spec); spec.loader.exec_module(bss)

out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
trained = {}
for line in open(a.trained_samples):
    s = json.loads(line)
    trained[(s["trial_name"], s["segment"])] = s
trained_trials = {k[0] for k in trained}

ROLLOUT_FIELDS = ["task_key", "task_version", "bench", "attempt", "trial_name", "batch_id",
                  "server_seed", "started_at", "finished_at", "split", "native", "joint_after",
                  "joint_strict", "audit_after", "audit_strict", "reward_basis", "rewards",
                  "interrupted", "exception", "training_allowed"]
COMPARE = ["task_key", "task_version", "bench", "attempt", "segment", "n_segments", "native",
           "joint_after", "joint_strict", "turns_in_segment", "dropped", "messages", "tools",
           "final_assistant", "target_text"]

st = collections.Counter(); per_bench = collections.defaultdict(collections.Counter)
mismatch = []
suffix = f"-{a.shard:02d}" if a.nshards > 1 else ""
fs = open(out_dir / f"samples{suffix}.jsonl", "w"); fr = open(out_dir / f"rollouts{suffix}.jsonl", "w")
for idx, line in enumerate(open(a.records)):
    if idx % a.nshards != a.shard:
        continue
    rec = json.loads(line)
    st["records"] += 1
    bench = rec.get("bench")
    kept_label = bss.pick_label(rec, "joint_after")      # DEB: joint_after, ADE/Spider2: native
    row = {k: rec.get(k) for k in ROLLOUT_FIELDS}
    row["native_pass"] = rec.get("native") == 1
    row["kept_label"] = kept_label
    row["in_lora_rs_v1"] = rec.get("trial_name") in trained_trials
    row["n_samples"] = 0
    reason = None
    if rec.get("campaign") != "rollouts-train-v1":
        reason = "other_campaign"
    elif rec.get("interrupted") or rec.get("exception") not in (None, "None"):
        reason = "interrupted_or_exception"
    elif not (rec.get("capture") or {}).get("complete"):
        reason = "capture_incomplete"
    trial = None
    if reason is None:
        cands = []
        if (rec.get("trial_dir") or "").strip():
            cands.append(Path(rec["trial_dir"]))
        if (rec.get("trial_rel") or "").strip():
            cands.append(Path(a.results_root) / rec["trial_rel"])
        trial = next((c for c in cands if (c / "agent" / "openai-requests").is_dir()), None)
        if trial is None:
            reason = "no_capture_dir"
    if reason is None:
        segs = bss.segments(bss.load_requests(trial))
        for si, seg in enumerate(segs):
            usable = [r for r in seg if r["kind"] == "turn"]
            if not usable:
                st["segment:no_usable_turn"] += 1; continue
            last = usable[-1]
            msgs = bss.prep_messages(last["request"].get("messages") or [])
            final = ((last["response"].get("choices") or [{}])[0].get("message") or {})
            if any(json.dumps(msgs[:len(p)]) != json.dumps(p) for p in
                   (bss.prep_messages(r["request"].get("messages") or []) for r in usable[:-1])):
                st["segment:prefix_broken"] += 1; continue
            s = {"campaign": rec.get("campaign"), "task_key": rec.get("task_key"),
                 "task_version": rec.get("task_version"), "bench": bench,
                 "attempt": rec.get("attempt"), "trial_name": rec.get("trial_name"),
                 "segment": si, "n_segments": len(segs),
                 "native": rec.get("native"), "joint_after": rec.get("joint_after"),
                 "joint_strict": rec.get("joint_strict"),
                 "native_pass": rec.get("native") == 1,
                 "kept_label": kept_label,
                 "kept_label_rule": "joint_after" if bench == "deb" else "native",
                 "in_lora_rs_v1": (rec.get("trial_name"), si) in trained,
                 "turns_in_segment": len(usable),
                 "dropped": {k: sum(1 for r in seg if r["kind"] == k) for k in ("summarizer", "dead")},
                 "messages": msgs, "tools": last["request"].get("tools"),
                 "final_assistant": {"content": final.get("content"),
                                     "reasoning_content": final.get("reasoning_content"),
                                     "tool_calls": final.get("tool_calls")},
                 "target_text": bss.assistant_target(final)}
            if s["in_lora_rs_v1"]:
                t = trained[(s["trial_name"], si)]
                bad = [k for k in COMPARE if json.dumps(t.get(k), sort_keys=True) != json.dumps(s.get(k), sort_keys=True)]
                if bad:
                    mismatch.append((s["trial_name"], si, bad))
            fs.write(json.dumps(s, ensure_ascii=False) + "\n")
            row["n_samples"] += 1; st["samples"] += 1
            per_bench[bench]["samples"] += 1
            per_bench[bench]["samples_native_pass"] += s["native_pass"]
            per_bench[bench]["samples_kept"] += kept_label == 1
        st["trials_with_samples" if row["n_samples"] else "trials_no_sample"] += 1
    else:
        st["skip:" + reason] += 1
    row["skip_reason"] = reason
    per_bench[bench]["trials"] += 1
    per_bench[bench]["trials_native_pass"] += row["native_pass"]
    per_bench[bench]["trials_kept"] += kept_label == 1
    fr.write(json.dumps(row, ensure_ascii=False) + "\n")
fs.close(); fr.close()

found = {(n, s) for n, s, _ in mismatch}
n_trained_found = 0
for line in open(out_dir / f"samples{suffix}.jsonl"):
    s = json.loads(line)
    n_trained_found += s["in_lora_rs_v1"]
report = {"counts": dict(st), "per_bench": {k: dict(v) for k, v in per_bench.items()},
          "lora_rs_v1_samples": len(trained), "lora_rs_v1_samples_rebuilt": n_trained_found,
          "lora_rs_v1_mismatches": mismatch[:20], "n_mismatches": len(mismatch),
          "spec_sha256": hashlib.sha256(open(a.spec, "rb").read()).hexdigest()}
(out_dir / f"report{suffix}.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
