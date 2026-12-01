#!/usr/bin/env python
"""samples.jsonl (from build_sft_samples_v1.py without --render, or from fetch_samples.py)
-> tokenized training rows.

Rendering and loss mask follow sft/README.md exactly, reusing the builder's own
functions (prep_messages, assistant_spans):
  * full = messages + final assistant (tool_call arguments json.loads'ed), rendered ONCE with
    the model's chat_template.jinja, tools passed, add_generation_prompt=False; thinking left
    to the template (default) or --preserve-thinking;
  * loss on each assistant span: after '<|im_start|>assistant\n' (+ '<think>\n' if present)
    through '<|im_end|>' inclusive; char spans -> token spans via offset mapping.

Selection is re-checked defensively (campaign, label rule); anything off is skipped and counted.

--model: a local directory with the tokenizer files and chat_template.jinja of
Qwen/Qwen3.6-35B-A3B at revision 995ad96eacd98c81ed38be0c5b274b04031597b0 (the weights are not
needed); default $MODEL_SNAPSHOT. The builder is imported from $SPEC_SCRIPT, default the
build_sft_samples_v1.py next to this file.

Output jsonl rows: {"id","input_ids","loss_spans":[[s,e),...],"n_tokens","n_loss_tokens","meta"}
"""
import argparse, collections, importlib.util, json, os, sys

MODEL_DIR = os.environ.get("MODEL_SNAPSHOT")
SPEC = os.environ.get("SPEC_SCRIPT", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "build_sft_samples_v1.py"))
IM_END = "<|im_end|>"

_spec = importlib.util.spec_from_file_location("bss", SPEC)
bss = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(bss)


def selection_ok(s):
    if s.get("campaign") != "rollouts-train-v1":
        return "other_campaign"
    bench = s.get("bench")
    want = s.get("joint_after") if bench == "deb" else s.get("native")
    if want != 1 or s.get("label") != 1:
        return "label_not_1"
    if bench == "deb" and s.get("label_field") != "joint_after":
        return "label_field_not_joint_after"
    return None


def render_sample(tok, s, preserve_thinking=False):
    msgs = s["messages"]  # already prep_messages'ed by the builder; re-prep is idempotent
    msgs = bss.prep_messages(msgs)
    fa = s["final_assistant"]
    tcs = bss.prep_messages([{"role": "assistant", "tool_calls": fa.get("tool_calls") or []}])[0]["tool_calls"]
    final = {"role": "assistant", "content": fa.get("content"),
             "reasoning_content": fa.get("reasoning_content"), "tool_calls": tcs}
    full = msgs + [final]
    kw = {"preserve_thinking": True} if preserve_thinking else {}
    text = tok.apply_chat_template(full, tools=s.get("tools"), add_generation_prompt=False,
                                   tokenize=False, **kw)
    spans = bss.assistant_spans(text)
    n_asst = sum(1 for m in full if m["role"] == "assistant")
    if spans is None or len(spans) != n_asst:
        raise ValueError(f"span count mismatch: {None if spans is None else len(spans)} vs {n_asst}")
    last = text[spans[-1][0]:spans[-1][1]]
    if last != s["target_text"] + IM_END:
        raise ValueError("last span != target_text + <|im_end|>")
    return text, spans


def take_rendered(s):
    """Contingency path (sft/README.md, "Pitfalls"): if the training venv's
    apply_chat_template does not match the server (prompt_off != 0), render with the kit's
    transformers 4.57.6 (--render) and train on THAT text. Tokenization is unaffected: the
    two versions were checked to tokenize identical text to identical ids."""
    text, spans = s.get("text"), s.get("assistant_spans")
    if text is None or spans is None:
        raise ValueError("sample has no stored text/assistant_spans (run the spec script with --render)")
    last = text[spans[-1][0]:spans[-1][1]]
    if last != s["target_text"] + IM_END:
        raise ValueError("stored last span != target_text + <|im_end|>")
    return text, [list(x) for x in spans]


def char_to_token_spans(offs, cspans, stats):
    tspans, j = [], 0
    for cs, ce in cspans:
        while j < len(offs) and offs[j][1] <= cs:
            j += 1
        ts = j
        if ts < len(offs) and offs[ts][0] != cs:
            stats["span_start_straddle"] += 1  # token begins before span start; include it
        while j < len(offs) and offs[j][0] < ce:
            j += 1
        if offs[j - 1][1] != ce:
            stats["span_end_straddle"] += 1
        tspans.append([ts, j])
    return tspans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--model", default=MODEL_DIR,
                    help="local dir with tokenizer files + chat_template.jinja (default $MODEL_SNAPSHOT)")
    ap.add_argument("--preserve-thinking", action="store_true")
    ap.add_argument("--use-rendered", action="store_true",
                    help="trust the text/assistant_spans stored by the spec script's --render\n(use when this venv's apply_chat_template does not match the server)")
    ap.add_argument("--dump-text", help="write first sample's rendering + decoded loss spans here")
    a = ap.parse_args()
    if not a.model:
        ap.error("pass --model or set MODEL_SNAPSHOT")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    st = collections.Counter(); lens = []
    with open(a.out, "w") as f:
        for i, line in enumerate(open(a.samples)):
            s = json.loads(line); st["in"] += 1
            why = selection_ok(s)
            if why:
                st["skip:" + why] += 1; continue
            try:
                text, cspans = (take_rendered(s) if a.use_rendered
                                else render_sample(tok, s, a.preserve_thinking))
            except Exception as e:
                st["skip:render_error"] += 1
                print(f"render error line {i} {s.get('trial_name')}: {e}", file=sys.stderr); continue
            if "You are the component that summarizes" in "".join(text[x:y] for x, y in cspans) \
                    or any("<state_snapshot>" in text[x:y] for x, y in cspans):
                st["skip:summarizer_in_target"] += 1; continue
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
            tspans = char_to_token_spans(offs, cspans, st)
            n_loss = sum(e - b for b, e in tspans)
            sid = f"{s.get('trial_name')}#seg{s.get('segment')}"
            row = {"id": sid, "input_ids": ids, "loss_spans": tspans, "n_tokens": len(ids),
                   "n_loss_tokens": n_loss,
                   "meta": {k: s.get(k) for k in ("task_key", "task_version", "bench", "attempt",
                                                   "trial_name", "segment", "n_segments",
                                                   "turns_in_segment", "label_field", "label")}}
            f.write(json.dumps(row) + "\n"); st["out"] += 1; lens.append((len(ids), n_loss))
            if a.dump_text and st["out"] == 1:
                with open(a.dump_text, "w") as g:
                    g.write(text + "\n\n======== LOSS SPANS (decoded tokens) ========\n")
                    for b, e in tspans:
                        g.write(f"--- [{b},{e})\n{tok.decode(ids[b:e])}\n")
    lens.sort()
    rep = {"stats": dict(st)}
    if lens:
        L = [x for x, _ in lens]
        q = lambda p: L[min(len(L) - 1, int(p * len(L)))]
        rep["tokens"] = {"n": len(L), "sum": sum(L), "mean": sum(L) // len(L), "p50": q(.5),
                         "p90": q(.9), "p99": q(.99), "max": L[-1],
                         "loss_tokens_sum": sum(y for _, y in lens),
                         "over_64k": sum(x > 65536 for x in L), "over_96k": sum(x > 98304 for x in L),
                         "over_128k": sum(x > 131072 for x in L)}
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
