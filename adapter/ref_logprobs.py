#!/usr/bin/env python
"""Reference per-token log-probs for one fixed token window, from three local paths:
base alone, base+peft adapter, merged weights.

Writes {"tokens":[...], "base":[...], "peft":[...], "merged":[...]} where each list holds
log P(token_i | token_0..i-1) for i>=1 (position 0 has no prediction).

These are the numbers vLLM's prompt_logprobs is compared against, so the window must be
chosen the same way on both sides: adapter/pick_window.py writes it once to a json and both
sides read that file.
"""
import argparse, gc, json, time
import torch


def load(path, device, adapter=None):
    from transformers import AutoConfig, Qwen3_5MoeForCausalLM
    cfg = AutoConfig.from_pretrained(path)
    tcfg = getattr(cfg, "text_config", cfg)
    tcfg.use_cache = False
    m = Qwen3_5MoeForCausalLM.from_pretrained(
        path, config=tcfg, dtype=torch.bfloat16, device_map={"": device},
        attn_implementation="sdpa", experts_implementation="grouped_mm")
    assert not [n for n, p in m.named_parameters() if p.device.type == "meta"]
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter, is_trainable=False)
    return m.eval()


@torch.no_grad()
def token_logprobs(model, ids, device, chunk=4096):
    t = torch.tensor(ids, device=device)[None]
    lg = model(input_ids=t, use_cache=False).logits[0].float()   # [T, V]
    out = []
    for s in range(0, lg.shape[0] - 1, chunk):
        e = min(s + chunk, lg.shape[0] - 1)
        lp = torch.log_softmax(lg[s:e], -1)
        tgt = t[0, s + 1:e + 1]
        out.append(lp.gather(1, tgt[:, None])[:, 0].cpu())
    del lg
    torch.cuda.empty_cache()
    return torch.cat(out).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True, help="json from pick_window.py")
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--merged")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    ids = json.load(open(a.window))["input_ids"]
    print(f"window: {len(ids)} tokens")
    res = {"tokens": ids}
    t0 = time.time()
    for name, path, ad in [("base", a.base, None), ("peft", a.base, a.adapter),
                           ("merged", a.merged, None)]:
        if path is None:
            continue
        print(f"== {name} ==", flush=True)
        m = load(path, dev, adapter=ad)
        res[name] = token_logprobs(m, ids, dev)
        del m; gc.collect(); torch.cuda.empty_cache()
        print(f"   done {time.time()-t0:.0f}s  sum logp {sum(res[name]):.2f}", flush=True)
    json.dump(res, open(a.out, "w"))
    print("->", a.out)


if __name__ == "__main__":
    main()
