#!/usr/bin/env python
"""Full --verify over every selected trial, but reporting WHICH trial and WHICH turn differs.

The spec script's --verify only prints aggregate counters; this lists the offending
trial/turn. It reuses the spec module's own functions (load_requests, segments,
prep_messages, assistant_target) so the rendering and the selection stay identical --
nothing about the comparison is reimplemented here.

It needs the raw Harbor trial directories (agent/openai-requests/) and the scorer's
records.jsonl: the server's own token counts it compares against are not in the Hugging Face
dataset. Run it under the python that tokenizes for training (lora-rs-v1: transformers 5.23.0;
4.57.6, the version vLLM served with, renders identically):
  nice -n 15 python -I sft/verify_full.py --records <records.jsonl> \
      --results-root <results> --model <snapshot> --out logs/verify-full.json
"""
import argparse, collections, importlib.util, json, os, sys, time
from pathlib import Path

SPEC = os.environ.get("SPEC_SCRIPT", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "build_sft_samples_v1.py"))
_s = importlib.util.spec_from_file_location("bss", SPEC)
bss = importlib.util.module_from_spec(_s); _s.loader.exec_module(bss)


def selected(recs, campaign, label_field):
    for r in recs:
        if r.get("campaign") != campaign: continue
        if not r.get("training_allowed"): continue
        if r.get("split") != "train": continue
        if r.get("interrupted") or r.get("exception") not in (None, "None"): continue
        if not (r.get("capture") or {}).get("complete"): continue
        label = r.get(label_field) if r.get("bench") == "deb" else r.get("native")
        if label != 1: continue
        yield r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--results-root")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--campaign", default="rollouts-train-v1")
    ap.add_argument("--label", default="joint_after")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    import transformers
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)

    st = collections.Counter(); mismatches = []; t0 = time.time()
    recs = [json.loads(l) for l in open(a.records)]
    sel = list(selected(recs, a.campaign, a.label))
    if a.limit:
        sel = sel[:a.limit]
    print(f"verifying {len(sel)} trials with transformers {transformers.__version__}", flush=True)

    for i, rec in enumerate(sel, 1):
        trial = Path(rec.get("trial_dir") or "")
        if not (rec.get("trial_dir") and trial.is_dir()) and a.results_root and rec.get("trial_rel"):
            trial = Path(a.results_root) / rec["trial_rel"]
        if not (trial / "agent" / "openai-requests").is_dir():
            st["trial:no_capture_dir"] += 1; continue
        st["trials"] += 1
        rows = bss.load_requests(trial)
        for si, seg in enumerate(bss.segments(rows)):
            usable = [r for r in seg if r["kind"] == "turn"]
            for ti, r in enumerate(usable):
                msgs = bss.prep_messages(r["request"].get("messages") or [])
                text = tok.apply_chat_template(msgs, tools=r["request"].get("tools"),
                                               add_generation_prompt=True, tokenize=False)
                n = len(tok(text, add_special_tokens=False)["input_ids"])
                pt = r["usage"].get("prompt_tokens")
                st["prompt_exact" if n == pt else "prompt_off"] += 1
                if n != pt:
                    mismatches.append({"kind": "prompt", "trial": rec.get("trial_name"),
                                       "bench": rec.get("bench"), "segment": si, "turn": ti,
                                       "file": Path(r["file"]).name, "ours": n, "server": pt,
                                       "delta": None if pt is None else n - pt})
                fm = ((r["response"].get("choices") or [{}])[0].get("message") or {})
                k = len(tok(bss.assistant_target(fm) + bss.IM_END, add_special_tokens=False)["input_ids"])
                ct = r["usage"].get("completion_tokens")
                st["target_exact" if k == ct else "target_off"] += 1
                if k != ct:
                    mismatches.append({"kind": "target", "trial": rec.get("trial_name"),
                                       "bench": rec.get("bench"), "segment": si, "turn": ti,
                                       "file": Path(r["file"]).name, "ours": k, "server": ct,
                                       "delta": None if ct is None else k - ct,
                                       "content_is_blank": not (fm.get("content") or "").strip()})
        if i % 10 == 0:
            print(f"  {i}/{len(sel)} trials, {st['prompt_exact']+st['prompt_off']} turns, "
                  f"off: prompt={st['prompt_off']} target={st['target_off']}, "
                  f"{time.time()-t0:.0f}s", flush=True)

    turns = st["prompt_exact"] + st["prompt_off"]
    rep = {"transformers": transformers.__version__, "trials": st["trials"], "turns": turns,
           "counters": dict(st), "elapsed_s": round(time.time() - t0),
           "prompt_off_pct": round(100 * st["prompt_off"] / max(1, turns), 3),
           "target_off_pct": round(100 * st["target_off"] / max(1, turns), 3),
           "target_off_all_delta_1_and_blank_content": all(
               m.get("delta") == 1 and m.get("content_is_blank")
               for m in mismatches if m["kind"] == "target") if mismatches else True,
           "mismatches": mismatches}
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "mismatches"}, indent=1))
    print(f"mismatch detail ({len(mismatches)} rows) -> {a.out}")
    # spec README: prompt must be exact; target may differ by 1 token on ~0.44% of turns
    # (a trailing newline after </tool_call> that the tool parser normalized away)
    print("GATE", "PASS" if st["prompt_off"] == 0 else f"FAIL prompt_off={st['prompt_off']}")


if __name__ == "__main__":
    main()
