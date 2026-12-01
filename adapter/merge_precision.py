#!/usr/bin/env python
"""How much of the LoRA delta survives being rounded back into bf16?

For every one of the 250 target tensors:
  exact    = W_base.float() + scale * B@A      (what the LoRA really asks for)
  stored   = exact.to(bfloat16)                (what a bf16 merge can hold)
  round_err= ||stored - exact|| / ||delta||    (fraction of the delta distorted by rounding)
Also reports the base weight's own bf16 quantum relative to the delta, which is the reason:
when ||delta||/||W|| is near 2^-8, the delta is the same size as one bf16 step.

    python adapter/merge_precision.py <base snapshot> <peft adapter dir> [out.json]

scale = alpha / r = 64 / 32 for lora-rs-v1. Reads the peft names (base_model.model.model.layers.N...).
"""
import json, os, sys, torch, collections
from safetensors import safe_open
from safetensors.torch import load_file

base, adapter = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else "logs/merge-precision.json"
scale = 2.0
ad = load_file(os.path.join(adapter, "adapter_model.safetensors"))
wmap = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
mods = sorted({k[len("base_model.model."):].rsplit(".lora_", 1)[0] for k in ad})
print("modules:", len(mods))

by_group = collections.defaultdict(list)
rows = []
for m in mods:
    bk = "model.language_model." + m[len("model."):] + ".weight"
    A = ad[f"base_model.model.{m}.lora_A.weight"].float()
    B = ad[f"base_model.model.{m}.lora_B.weight"].float()
    delta = (B @ A) * scale
    with safe_open(os.path.join(base, wmap[bk]), "pt") as f:
        W = f.get_tensor(bk)
    exact = W.float() + delta
    stored = exact.to(torch.bfloat16).float()
    dn = delta.norm().item()
    r = {"m": m,
         "delta_rel_W": (dn / W.float().norm()).item(),
         "round_err_over_delta": ((stored - exact).norm() / dn).item()}
    rows.append(r)
    g = ("self_attn" if ".self_attn." in m else
         "linear_attn" if ".linear_attn." in m else "shared_expert")
    by_group[g].append(r)

def summ(rs, name):
    a = sorted(x["round_err_over_delta"] for x in rs)
    b = sorted(x["delta_rel_W"] for x in rs)
    q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))]
    print(f"{name:14} n={len(rs):3}  round_err/||delta||  p50 {q(a,.5):.4f}  p90 {q(a,.9):.4f}  "
          f"max {a[-1]:.4f}   ||delta||/||W||  p50 {q(b,.5):.5f}  max {b[-1]:.5f}")

summ(rows, "ALL")
for g in sorted(by_group):
    summ(by_group[g], g)
print("\nbf16 relative quantum 2^-8 =", 2**-8)
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump(rows, open(out, "w"), indent=1)
print("->", out)
