#!/usr/bin/env python3
"""Load Qwen3.6-35B-A3B with this adapter in transformers + peft, check that the adapter
changes the model, and optionally generate a reply.

The adapter was trained on the text-only class Qwen3_5MoeForCausalLM, built from the
checkpoint's text_config, so its tensor names (base_model.model.model.layers.N...) match only
that class. Load it the way this script does. The multimodal class names its modules
differently and peft would match nothing.

Needs one GPU with about 80 GB (the bf16 base is about 67 GB). Versions used in training:
see requirements/peft.txt.

    python eval/load_peft.py                          # adapter on/off check on a fixed text
    python eval/load_peft.py --generate "Write a dbt model that ..."
    python eval/load_peft.py --adapter ./local-copy   # a local download of the adapter repo (root folder)
"""
import argparse
import sys

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen3_5MoeForCausalLM
from peft import PeftModel

BASE = "Qwen/Qwen3.6-35B-A3B"
REVISION = "995ad96eacd98c81ed38be0c5b274b04031597b0"
ADAPTER = "lanczos/Qwen3.6-35B-A3B-dbt-bench-LoRA"

TEXT = """-- models/marts/fct_orders.sql
with orders as (
    select * from {{ ref('stg_orders') }}
),
payments as (
    select order_id, sum(amount) as amount
    from {{ ref('stg_payments') }}
    group by 1
)
select o.order_id, o.customer_id, o.order_date, coalesce(p.amount, 0) as amount
from orders o
left join payments p using (order_id)
"""


def load(adapter=ADAPTER, base=BASE, revision=REVISION, device="cuda:0"):
    cfg = AutoConfig.from_pretrained(base, revision=revision)
    text_cfg = getattr(cfg, "text_config", cfg)
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        base, revision=revision, config=text_cfg, dtype=torch.bfloat16,
        device_map={"": device}, attn_implementation="sdpa",
        experts_implementation="grouped_mm")
    if any(p.device.type == "meta" for p in model.parameters()):
        sys.exit("some base weights did not load (still on the meta device)")
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    return model.eval()


@torch.no_grad()
def token_logprobs(model, ids):
    logits = model(input_ids=ids, use_cache=False).logits[0].float()
    lp = torch.log_softmax(logits[:-1], dim=-1)
    return lp.gather(1, ids[0, 1:, None])[:, 0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adapter", default=ADAPTER, help="hub id or local path of the adapter repo (root folder, peft names)")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--generate", help="a user message to answer with the adapter")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base, revision=a.revision)
    model = load(a.adapter, a.base, a.revision, a.device)

    ids = tok(TEXT, return_tensors="pt").input_ids.to(a.device)
    with_adapter = token_logprobs(model, ids)
    with model.disable_adapter():
        base_only = token_logprobs(model, ids)
    diff = (with_adapter - base_only).abs()
    print(f"tokens {ids.shape[1]}  sum logp: base {base_only.sum():.2f}, adapter "
          f"{with_adapter.sum():.2f}  mean |diff| {diff.mean():.4f}  max |diff| {diff.max():.3f}")
    if diff.max().item() == 0.0:
        sys.exit("FAIL: the adapter does not change the model (no module matched?)")
    print("OK: the adapter changes the model's log-probs")

    if a.generate:
        prompt = tok.apply_chat_template([{"role": "user", "content": a.generate}],
                                         add_generation_prompt=True, tokenize=False)
        enc = tok(prompt, return_tensors="pt").to(a.device)
        out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=True,
                             temperature=0.6, top_p=0.95, top_k=20)
        print(tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
