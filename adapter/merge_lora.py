#!/usr/bin/env python
"""Merge a LoRA adapter into the base weights AT THE SAFETENSORS LEVEL.

Why not peft's merge_and_unload + save_pretrained: transformers 5 can rename keys or change
the sharding/format on save, and vLLM then sees a different structure than the base. Here the
output is byte-for-byte the same layout as the base -- same tensor names, shapes, dtypes, shard
split and index.json -- only the 250 LoRA-targeted weights have different numbers.

Key mapping (this model is multimodal, the text tower is nested):
    adapter: base_model.model.model.layers.{N}.{sub}.lora_{A,B}.weight
    base:    model.language_model.layers.{N}.{sub}.weight
train.py loaded the text-only Qwen3_5MoeForCausalLM, whose state dict drops `language_model`,
so the adapter keys lack it and we have to put it back.

W' = W + (alpha/r) * B @ A, accumulated in fp32 then cast back to the base dtype.

Hard check (required): every LoRA module must resolve to exactly one base tensor, and the
number of merged tensors must equal the number of LoRA modules. Otherwise: abort.
"""
import argparse, hashlib, json, os, shutil, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ADAPTER_PREFIX = "base_model.model."


def build_modules(adapter_path):
    """-> {module_path: {"A": tensor, "B": tensor}} with module_path in base_model-stripped form."""
    sd = load_file(adapter_path)
    mods = {}
    for k, v in sd.items():
        if not k.startswith(ADAPTER_PREFIX):
            sys.exit(f"ABORT: unexpected adapter key without {ADAPTER_PREFIX!r}: {k}")
        rest = k[len(ADAPTER_PREFIX):]
        for which in ("lora_A", "lora_B"):
            suf = f".{which}.weight"
            if rest.endswith(suf):
                mods.setdefault(rest[:-len(suf)], {})[which[-1]] = v
                break
        else:
            sys.exit(f"ABORT: adapter key is neither lora_A nor lora_B: {k}")
    bad = [m for m, d in mods.items() if set(d) != {"A", "B"}]
    if bad:
        sys.exit(f"ABORT: {len(bad)} modules missing an A or B half, e.g. {bad[:3]}")
    return mods


def to_base_key(module_path):
    """model.layers.N.sub -> model.language_model.layers.N.sub.weight"""
    if not module_path.startswith("model.layers."):
        sys.exit(f"ABORT: module path does not start with 'model.layers.': {module_path}")
    return "model.language_model." + module_path[len("model."):] + ".weight"


def sha256(path, buf=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True, help="ckpt dir with adapter_model.safetensors + adapter_config.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="only check the mapping, write nothing")
    a = ap.parse_args()
    t0 = time.time()

    cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json")))
    r, alpha = cfg["r"], cfg["lora_alpha"]
    if cfg.get("use_rslora") or cfg.get("use_dora"):
        sys.exit("ABORT: rslora/dora changes the scale; this script assumes plain LoRA")
    if cfg.get("lora_bias") or cfg.get("modules_to_save"):
        sys.exit("ABORT: adapter has bias or modules_to_save; not handled")
    scale = alpha / r
    print(f"adapter r={r} alpha={alpha} -> scale={scale}")

    mods = build_modules(os.path.join(a.adapter, "adapter_model.safetensors"))
    print(f"LoRA modules: {len(mods)}")

    index_name = "model.safetensors.index.json"
    index = json.load(open(os.path.join(a.base, index_name)))
    wmap = index["weight_map"]

    # ---- hard check: every module -> exactly one existing base tensor, no collisions ----
    tgt = {}
    for m in sorted(mods):
        bk = to_base_key(m)
        if bk not in wmap:
            sys.exit(f"ABORT: no base tensor for LoRA module {m}\n  looked for: {bk}")
        if bk in tgt:
            sys.exit(f"ABORT: two LoRA modules map to the same base tensor {bk}")
        tgt[bk] = m
    if len(tgt) != len(mods):
        sys.exit(f"ABORT: matched {len(tgt)} tensors for {len(mods)} modules")
    print(f"mapping OK: {len(tgt)} base tensors matched, one per LoRA module")

    # ---- shape check before touching anything ----
    for bk, m in sorted(tgt.items()):
        A, B = mods[m]["A"], mods[m]["B"]
        shard = wmap[bk]
        with safe_open(os.path.join(a.base, shard), "pt") as f:
            shp = tuple(f.get_slice(bk).get_shape())
        want = (B.shape[0], A.shape[1])
        if shp != want:
            sys.exit(f"ABORT: shape mismatch for {bk}: base {shp} vs B@A {want}")
        if A.shape[0] != r or B.shape[1] != r:
            sys.exit(f"ABORT: rank mismatch for {m}: A{tuple(A.shape)} B{tuple(B.shape)} r={r}")
    print("shape check OK for all target tensors")
    if a.dry_run:
        print("dry run: nothing written"); return

    os.makedirs(a.out, exist_ok=True)
    by_shard = {}
    for bk, m in tgt.items():
        by_shard.setdefault(wmap[bk], []).append(bk)

    merged, stats = 0, []
    shards = sorted(set(wmap.values()))
    for i, shard in enumerate(shards, 1):
        src, dst = os.path.join(a.base, shard), os.path.join(a.out, shard)
        keys = by_shard.get(shard)
        if not keys:
            shutil.copyfile(src, dst)
            print(f"[{i}/{len(shards)}] {shard}: no targets, copied verbatim", flush=True)
            continue
        tensors = load_file(src)
        for bk in keys:
            m = tgt[bk]
            A, B = mods[m]["A"], mods[m]["B"]
            W = tensors[bk]
            dt = W.dtype
            delta = (B.float() @ A.float()) * scale
            Wn = (W.float() + delta).to(dt)
            rel = (delta.norm() / W.float().norm()).item()
            stats.append((bk, rel, delta.abs().max().item()))
            tensors[bk] = Wn
            merged += 1
        save_file(tensors, dst, metadata={"format": "pt"})
        del tensors
        print(f"[{i}/{len(shards)}] {shard}: merged {len(keys)} tensors", flush=True)

    if merged != len(mods):
        sys.exit(f"ABORT: merged {merged} tensors but there are {len(mods)} LoRA modules")
    print(f"\nmerged {merged} tensors == {len(mods)} LoRA modules  OK")

    # ---- non-weight files, verbatim ----
    copied = []
    for f in sorted(os.listdir(a.base)):
        if f.endswith(".safetensors"):
            continue
        s = os.path.join(a.base, f)
        if os.path.isfile(s):
            shutil.copyfile(s, os.path.join(a.out, f)); copied.append(f)
    print("copied non-weight files:", copied)

    # index.json must be identical to the base's
    assert sha256(os.path.join(a.base, index_name)) == sha256(os.path.join(a.out, index_name))
    print("index.json identical to base: OK")

    stats.sort(key=lambda x: -x[1])
    rep = {"base": a.base, "adapter": a.adapter, "out": a.out, "r": r, "alpha": alpha,
           "scale": scale, "lora_modules": len(mods), "merged_tensors": merged,
           "shards": len(shards), "elapsed_s": round(time.time() - t0),
           "delta_rel_norm": {"max": stats[0][1], "min": stats[-1][1],
                              "mean": sum(s[1] for s in stats) / len(stats)},
           "top10_by_rel_norm": [{"tensor": k, "rel_norm": v, "max_abs": m} for k, v, m in stats[:10]]}
    json.dump(rep, open(os.path.join(a.out, "MERGE-REPORT.json"), "w"), indent=1)
    print("\n" + json.dumps({k: v for k, v in rep.items() if k != "top10_by_rel_norm"}, indent=1))

    # ---- SHA256SUMS ----
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as f:
        for fn in sorted(os.listdir(a.out)):
            if fn == "SHA256SUMS":
                continue
            p = os.path.join(a.out, fn)
            if os.path.isfile(p):
                f.write(f"{sha256(p)}  {fn}\n")
    print("wrote SHA256SUMS")
    print(f"DONE in {time.time()-t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
