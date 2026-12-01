#!/usr/bin/env python
"""Ask a running vLLM server for prompt_logprobs over a fixed token window, for one or more
served model names (e.g. the base and a runtime LoRA module), and save them.

/v1/completions accepts a list of token ids as `prompt`, so no re-tokenization can creep in.
max_tokens=1 and temperature=0 keep the generation irrelevant; what we want is
prompt_logprobs, i.e. log P(token_i | token_0..i-1) for the prompt itself.
"""
import argparse, json, urllib.request


def ask(port, model, ids, timeout=900):
    body = json.dumps({"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
                       "prompt_logprobs": 0, "echo": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def extract(resp, ids):
    """vLLM returns prompt_logprobs as a list aligned with the prompt tokens; entry 0 is null
    (nothing to condition on). Pull out the log-prob the server assigned to the ACTUAL token."""
    pl = resp["choices"][0].get("prompt_logprobs")
    if pl is None:
        raise SystemExit("server returned no prompt_logprobs")
    out = []
    for i, entry in enumerate(pl):
        if entry is None:
            continue
        tid = str(ids[i])
        if tid in entry:
            out.append(entry[tid]["logprob"])
        else:                      # only the sampled top-k came back; take the single entry
            k = next(iter(entry))
            out.append(entry[k]["logprob"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--window", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = json.load(open(a.window))["input_ids"]
    res = {"tokens": ids}
    for m in a.models:
        r = ask(a.port, m, ids)
        lp = extract(r, ids)
        res[m] = lp
        print(f"{m:28} n={len(lp)}  sum logp {sum(lp):.2f}  mean {sum(lp)/len(lp):.4f}",
              flush=True)
    json.dump(res, open(a.out, "w"))
    print("->", a.out)


if __name__ == "__main__":
    main()
