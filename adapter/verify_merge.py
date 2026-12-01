#!/usr/bin/env python
"""Verify a merged checkpoint against base+adapter: same logits?

Path 1: base weights + the peft adapter applied at runtime.
Path 2: the merged directory on its own.
Both are loaded exactly the way train.py loaded the base (text-only Qwen3_5MoeForCausalLM with
config.text_config), so the only difference under test is "LoRA applied at runtime" vs
"LoRA baked into the weights".

Reported per sample: max |logit diff|, mean |logit diff|, and KL(P_runtime || P_merged) in nats
averaged over positions, plus argmax agreement.

The two models do not sit on the GPU at once: path 1 runs, logits go to CPU, the model is
freed, then path 2 runs.
"""
import argparse, json, gc, time
import torch


def load(path, device, adapter=None):
    from transformers import AutoConfig, Qwen3_5MoeForCausalLM
    cfg = AutoConfig.from_pretrained(path)
    tcfg = getattr(cfg, "text_config", cfg)
    tcfg.use_cache = False
    m = Qwen3_5MoeForCausalLM.from_pretrained(
        path, config=tcfg, dtype=torch.bfloat16, device_map={"": device},
        attn_implementation="sdpa", experts_implementation="grouped_mm")
    meta = [n for n, p in m.named_parameters() if p.device.type == "meta"]
    assert not meta, f"params left on meta: {meta[:5]}"
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter, is_trainable=False)
        print(f"  adapter applied: {adapter}")
    return m.eval()


@torch.no_grad()
def logits_for(model, batches, device):
    out = []
    for ids in batches:
        t = torch.tensor(ids, device=device)[None]
        lg = model(input_ids=t, use_cache=False).logits[0]  # [T, V]
        out.append(lg.float().cpu())
        del lg
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--len", type=int, default=4096)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    t0 = time.time()

    # NOTE: the FIRST ~4k tokens of these samples are byte-identical across trials (shared
    # system prompt + tool definitions), so a head window tests only one distinct input.
    # Take the TAIL window instead, and one sample per bench.
    pool = {}
    for line in open(a.data):
        r = json.loads(line)
        if r["n_tokens"] >= a.len:
            pool.setdefault(r["meta"]["bench"], []).append(r)
    rows = []
    for b in sorted(pool):
        rows.extend(pool[b][:1])
    rows = rows[:a.n]
    batches = [r["input_ids"][-a.len:] for r in rows]
    import hashlib
    print(f"{len(batches)} samples (tail {a.len} tokens, one per bench):")
    for r, ids in zip(rows, batches):
        print("  ", r["id"], r["meta"]["bench"], "md5", hashlib.md5(bytes(str(ids), "utf8")).hexdigest()[:12])

    print("\n== path 0: base alone (no LoRA) ==")
    m = load(a.base, dev)
    L0 = logits_for(m, batches, dev)
    del m; gc.collect(); torch.cuda.empty_cache()
    print(f"  done, {time.time()-t0:.0f}s")

    print("\n== path 1: base + peft adapter ==")
    m = load(a.base, dev, adapter=a.adapter)
    L1 = logits_for(m, batches, dev)
    del m; gc.collect(); torch.cuda.empty_cache()
    print(f"  done, {time.time()-t0:.0f}s")

    print("\n== path 2: merged weights ==")
    m = load(a.merged, dev)
    L2 = logits_for(m, batches, dev)
    del m; gc.collect(); torch.cuda.empty_cache()
    print(f"  done, {time.time()-t0:.0f}s")

    def cmp(x, y):
        d = (x - y).abs()
        lpx, lpy = torch.log_softmax(x, -1), torch.log_softmax(y, -1)
        kl = (lpx.exp() * (lpx - lpy)).sum(-1)
        return {"max_abs_logit_diff": d.max().item(), "mean_abs_logit_diff": d.mean().item(),
                "kl_mean_nats": kl.mean().item(), "kl_max_nats": kl.max().item(),
                "argmax_agreement": (x.argmax(-1) == y.argmax(-1)).float().mean().item()}

    res = []
    for r, b0, x, y in zip(rows, L0, L1, L2):
        e = {"id": r["id"], "bench": r["meta"]["bench"], "tokens": x.shape[0],
             "logit_scale_mean_abs": x.abs().mean().item(),
             "lora_effect__peft_vs_base": cmp(x, b0),
             "merge_error__merged_vs_peft": cmp(x, y),
             "merged_effect__merged_vs_base": cmp(y, b0)}
        # how big is the merge error compared with the LoRA's own effect?
        e["merge_err_over_lora_effect__mean_abs"] = (
            e["merge_error__merged_vs_peft"]["mean_abs_logit_diff"] /
            max(1e-12, e["lora_effect__peft_vs_base"]["mean_abs_logit_diff"]))
        e["merge_err_over_lora_effect__kl"] = (
            e["merge_error__merged_vs_peft"]["kl_mean_nats"] /
            max(1e-12, e["lora_effect__peft_vs_base"]["kl_mean_nats"]))
        res.append(e)
        print("\n" + json.dumps(e, indent=1))

    rep = {"base": a.base, "adapter": a.adapter, "merged": a.merged, "len": a.len,
           "samples": res, "elapsed_s": round(time.time() - t0),
           "worst_merge_err_over_lora_effect__mean_abs":
               max(x["merge_err_over_lora_effect__mean_abs"] for x in res),
           "worst_merge_err_over_lora_effect__kl":
               max(x["merge_err_over_lora_effect__kl"] for x in res),
           "min_argmax_agreement_merged_vs_peft":
               min(x["merge_error__merged_vs_peft"]["argmax_agreement"] for x in res)}
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
    print("\n" + json.dumps({k: v for k, v in rep.items() if k != "samples"}, indent=1))
    print("MERGE_VERIFY_DONE")


if __name__ == "__main__":
    main()
