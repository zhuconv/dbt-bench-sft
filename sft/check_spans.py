#!/usr/bin/env python3
"""Check that convert.py's loss spans cover exactly the model's own turns. CPU only.

    python sft/check_spans.py work/samples.jsonl work/train.jsonl --model <tokenizer dir>

For every row of train.jsonl and its sample (matched by id), the sample is rendered again with
convert.py's own render_sample, and the row must satisfy:
  * input_ids are the tokenization of that text;
  * every loss span starts and ends on a token boundary that is exactly the character span of an
    assistant turn (after '<|im_start|>assistant\\n' and an opening '<think>\\n', through
    '<|im_end|>'), its tokens decode to that text, and its last token is <|im_end|>;
  * there is one span per assistant turn, and the last one decodes to target_text + '<|im_end|>';
  * n_loss_tokens is the sum of the span lengths.
Exit status 1 if any row fails.
"""
import argparse, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("convert", os.path.join(HERE, "convert.py"))
convert = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(convert)
IM_END = convert.IM_END


def check_row(tok, s, row, im_end_id, preserve_thinking=False):
    errs = []
    text, cspans = convert.render_sample(tok, s, preserve_thinking)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if ids != row["input_ids"]:
        errs.append("input_ids differ from the tokenization of the rendered text")
    if len(row["loss_spans"]) != len(cspans):
        errs.append(f"{len(row['loss_spans'])} loss spans for {len(cspans)} assistant turns")
    for k, ((ts, te), (cs, ce)) in enumerate(zip(row["loss_spans"], cspans)):
        if offs[ts][0] != cs or offs[te - 1][1] != ce:
            errs.append(f"span {k}: token boundaries {offs[ts][0]}..{offs[te - 1][1]} != turn {cs}..{ce}")
        dec = tok.decode(ids[ts:te], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if dec != text[cs:ce]:
            errs.append(f"span {k}: decoded tokens != turn text")
        if ids[te - 1] != im_end_id:
            errs.append(f"span {k}: does not end with <|im_end|>")
    ts, te = row["loss_spans"][-1]
    last = tok.decode(ids[ts:te], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if last != s["target_text"] + IM_END:
        errs.append("last span != target_text + <|im_end|>")
    if row["n_loss_tokens"] != sum(e - b for b, e in row["loss_spans"]):
        errs.append("n_loss_tokens != sum of span lengths")
    return errs, len(cspans), len(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("samples")
    ap.add_argument("train")
    ap.add_argument("--model", default=os.environ.get("MODEL_SNAPSHOT"),
                    help="local dir with tokenizer files + chat_template.jinja (default $MODEL_SNAPSHOT)")
    ap.add_argument("--preserve-thinking", action="store_true", help="if convert.py used it")
    a = ap.parse_args()
    if not a.model:
        ap.error("pass --model or set MODEL_SNAPSHOT")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    im_end_id = tok.convert_tokens_to_ids(IM_END)

    samples = {}
    for line in open(a.samples):
        s = json.loads(line)
        samples[f"{s.get('trial_name')}#seg{s.get('segment')}"] = s
    n = bad = turns = loss = 0
    for line in open(a.train):
        row = json.loads(line)
        n += 1
        s = samples.get(row["id"])
        if s is None:
            print(f"FAIL {row['id']}: no such sample in {a.samples}"); bad += 1; continue
        errs, n_turns, n_chars = check_row(tok, s, row, im_end_id, a.preserve_thinking)
        turns += n_turns; loss += row["n_loss_tokens"]
        print(f"{'ok  ' if not errs else 'FAIL'} {row['id']}: {row['n_tokens']} tokens, "
              f"{n_turns} assistant turns, {row['n_loss_tokens']} loss tokens"
              + ("" if not errs else "\n     " + "\n     ".join(errs[:5])))
        bad += bool(errs)
    print(f"\n{n} rows, {turns} assistant turns, {loss} loss tokens: "
          f"{'all spans match' if not bad else f'{bad} rows FAILED'}")
    sys.exit(1 if bad or not n else 0)


if __name__ == "__main__":
    main()
