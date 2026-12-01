#!/usr/bin/env python
"""LoRA multi-turn SFT for Qwen3.6-35B-A3B (qwen3_5_moe), text-only — 4x GB200 DDP.

4-GPU version of an earlier single-node H100 script. Differences:
  - Data parallel over 4 GB200s (torchrun --nproc_per_node 4): each rank holds a FULL
    bf16 copy of the model on its own GPU (35B bf16 ~70 GB, 186 GB/GPU) + LoRA adapters.
  - No DDP wrapper: only LoRA params are trainable (tens of MB), so grads are
    all-reduced by hand after the local micro-batch. That keeps gradient checkpointing
    and the MoE routing out of DDP's bucket/unused-param machinery.
  - loss is normalized by the TOTAL number of loss tokens in the whole global batch
    (all-reduced before backward), so it matches single-GPU token normalization exactly.
  - Micro-batches inside a global batch are assigned to ranks by longest-first packing
    on sequence length, so ranks finish at roughly the same time.
  - Gradient checkpointing per decoder layer; chunked cross-entropy on assistant
    positions only (full [T, 248k] logits never materialized).
  - MoE token chunking (--moe-chunk, ported from the H100 script): the routed-experts
    forward runs in token chunks, each under its own checkpoint, which removes the
    S*top_k*hidden grouped_mm peak that OOMs past ~100k tokens.
  - Long samples are truncated at the end of the last assistant turn that fits, never
    mid-turn; --resume restores adapter + optimizer + step.

Metrics -> <out>/metrics.jsonl (+ tensorboard on rank 0), LoRA ckpts -> <out>/ckpt-<tag>/

--model (default $MODEL_SNAPSHOT) is a local snapshot of Qwen/Qwen3.6-35B-A3B at revision
995ad96eacd98c81ed38be0c5b274b04031597b0. Loading it from node-local disk is much faster when
four ranks read it at once.
"""
import argparse, json, math, os, random, time
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

MODEL_DIR = os.environ.get("MODEL_SNAPSHOT")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="jsonl from convert.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL_DIR, required=MODEL_DIR is None,
                    help="local base model snapshot (default: $MODEL_SNAPSHOT)")
    ap.add_argument("--max-len", type=int, default=131072,
                    help="vLLM served with --max-model-len 131072, so no sample can exceed it")
    ap.add_argument("--long-policy", choices=["drop", "truncate"], default="truncate")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1, help="optimizer steps (overrides epochs)")
    ap.add_argument("--global-batch", type=int, default=16, help="trajectories per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--targets", default="attn,linear_attn,shared_expert",
                    help="comma list of groups: attn,linear_attn,shared_expert,experts")
    ap.add_argument("--loss-norm", choices=["token", "sample"], default="token")
    ap.add_argument("--ce-chunk", type=int, default=2048)
    ap.add_argument("--save-every", type=int, default=8, help="save every N steps (end of epoch always saves)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--resume", help="ckpt dir to resume from (adapter + trainer_state.pt)")
    ap.add_argument("--moe-chunk", type=int, default=16384,
                    help="run routed experts in token chunks, each under its own checkpoint (0=off); "
                         "cuts the S*top_k*hidden grouped_mm peak that OOMs >100k tokens")
    ap.add_argument("--experts-impl", default="grouped_mm")
    ap.add_argument("--bench", action="store_true", help="per-sample memory/timing, length-sorted order")
    ap.add_argument("--time-budget", type=float, default=0.0,
                    help="seconds; stop (and checkpoint) before exceeding this")
    return ap.parse_args()


GROUPS = {
    "attn": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"],
    "linear_attn": ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"],
    "shared_expert": ["shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"],
}

RANK = int(os.environ.get("RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))


def log(*a):
    if RANK == 0:
        print(*a, flush=True)


def load_model(args, device):
    from transformers import AutoConfig, Qwen3_5MoeForCausalLM
    cfg = AutoConfig.from_pretrained(args.model)
    tcfg = getattr(cfg, "text_config", cfg)
    tcfg.use_cache = False
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        args.model, config=tcfg, dtype=torch.bfloat16, device_map={"": device},
        attn_implementation=args.attn, experts_implementation=args.experts_impl)
    missing = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    assert not missing, f"params left on meta: {missing[:5]}"
    return model


def patch_moe_chunking(model, chunk):
    """Wrap each routed-experts forward: split tokens into chunks, checkpoint each chunk, concat.
    Numerically identical to the unchunked forward (routing is per token). Ported from the H100
    script: without it the S*top_k*hidden grouped_mm intermediates OOM past ~100k tokens."""
    n = 0
    for name, mod in model.named_modules():
        if type(mod).__name__ == "Qwen3_5MoeExperts":
            orig = mod.forward

            def fwd(hidden_states, top_k_index, top_k_weights, _orig=orig):
                T = hidden_states.shape[0]
                if T <= chunk:
                    return _orig(hidden_states, top_k_index, top_k_weights)
                outs = []
                for s in range(0, T, chunk):
                    sl = slice(s, s + chunk)
                    if torch.is_grad_enabled():
                        outs.append(checkpoint(_orig, hidden_states[sl], top_k_index[sl],
                                               top_k_weights[sl], use_reentrant=False))
                    else:
                        outs.append(_orig(hidden_states[sl], top_k_index[sl], top_k_weights[sl]))
                return torch.cat(outs, 0)
            mod.forward = fwd; n += 1
    log(f"moe chunking: patched {n} expert modules, chunk={chunk}")
    assert n > 0, "no Qwen3_5MoeExperts modules found -- --moe-chunk would be a no-op"


def add_lora(model, args):
    from peft import LoraConfig, get_peft_model
    groups = [g for g in args.targets.split(",") if g]
    mods = sum((GROUPS[g] for g in groups if g in GROUPS), [])
    params = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"] if "experts" in groups else []
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                     target_modules=mods or None, target_parameters=params or None,
                     bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    if RANK == 0:
        model.print_trainable_parameters()
    return model


def chunked_ce(hidden, lm_head, targets, chunk):
    """hidden [N, H] (only loss positions), targets [N]. Returns summed loss (fp32)."""
    W = lm_head.weight
    total = hidden.new_zeros((), dtype=torch.float32)

    def f(h, t):
        logits = F.linear(h, W).float()
        return F.cross_entropy(logits, t, reduction="sum")
    for s in range(0, hidden.shape[0], chunk):
        total = total + checkpoint(f, hidden[s:s + chunk], targets[s:s + chunk], use_reentrant=False)
    return total


def load_data(args):
    rows = [json.loads(l) for l in open(args.data)]
    out, dropped, trunc = [], 0, 0
    for r in rows:
        ids, spans = r["input_ids"], r["loss_spans"]
        if len(ids) > args.max_len:
            if args.long_policy == "drop":
                dropped += 1; continue
            # keep the prefix up to the end of the last assistant turn that fits (ends on <|im_end|>)
            keep = [[s_, e_] for s_, e_ in spans if e_ <= args.max_len]
            if not keep:
                dropped += 1; continue
            cut = keep[-1][1]
            ids, spans = ids[:cut], keep
            trunc += 1
        mask = torch.zeros(len(ids), dtype=torch.bool)
        for s, e in spans:
            mask[s:e] = True
        # label at position p predicts token p; shift: predict token p from hidden p-1
        tgt_pos = mask.nonzero().squeeze(1)
        tgt_pos = tgt_pos[tgt_pos > 0]
        if len(tgt_pos) == 0:
            dropped += 1; continue
        out.append({"id": r["id"], "ids": torch.tensor(ids), "tgt_pos": tgt_pos})
    log(f"data: {len(out)} samples (dropped {dropped}, truncated {trunc}); "
        f"tokens={sum(len(o['ids']) for o in out)} loss_tokens={sum(len(o['tgt_pos']) for o in out)}")
    return out


def pack(batch, world):
    """longest-first greedy assignment of samples to ranks; returns list[world][...]."""
    order = sorted(range(len(batch)), key=lambda i: -len(batch[i]["ids"]))
    bins, load = [[] for _ in range(world)], [0] * world
    for i in order:
        j = min(range(world), key=lambda k: (load[k], len(bins[k])))
        bins[j].append(batch[i]); load[j] += len(batch[i]["ids"])
    return bins


def main():
    args = parse()
    t_start = time.time()
    if WORLD > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(LOCAL_RANK)
    device = torch.device("cuda", LOCAL_RANK)
    if RANK == 0:
        os.makedirs(args.out, exist_ok=True)
        json.dump(vars(args) | {"world_size": WORLD}, open(os.path.join(args.out, "args.json"), "w"), indent=1)
    random.seed(args.seed); torch.manual_seed(args.seed)

    data = load_data(args)
    t0 = time.time()
    model = load_model(args, device)
    if args.moe_chunk > 0:
        patch_moe_chunking(model, args.moe_chunk)
    log(f"model loaded in {time.time()-t0:.0f}s")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = add_lora(model, args)
    model.enable_input_require_grads()
    base = model.base_model.model  # Qwen3_5MoeForCausalLM
    lm_head = base.lm_head
    trainable = [p for p in model.parameters() if p.requires_grad]
    # LoRA init is deterministic given the seed, but broadcast anyway so ranks are bit-identical
    if WORLD > 1:
        for p in trainable:
            dist.broadcast(p.data, src=0)
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.wd)

    gb = args.global_batch
    # epochs are separate shuffles; the last batch of an epoch may be partial (no wrap-around)
    def epoch_batches(ep):
        order = list(range(len(data)))
        random.Random(args.seed + ep).shuffle(order)
        if args.bench:
            order.sort(key=lambda i: len(data[i]["ids"]))
        return [order[i:i + gb] for i in range(0, len(order), gb)]
    steps_per_epoch = len(epoch_batches(0))
    n_ep = math.ceil(args.epochs)
    plan = [(ep, bi) for ep in range(n_ep) for bi in range(steps_per_epoch)]
    plan = plan[:round(steps_per_epoch * args.epochs)]
    total = min(args.max_steps, len(plan)) if args.max_steps > 0 else len(plan)
    log(f"world={WORLD} global_batch={gb} steps/epoch={steps_per_epoch} total_steps={total}")

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = (s - args.warmup) / max(1, total - args.warmup)
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p)))

    step = 0
    if args.resume:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        sd = load_file(os.path.join(args.resume, "adapter_model.safetensors"))
        res = set_peft_model_state_dict(model, sd)
        assert not getattr(res, "unexpected_keys", []), res.unexpected_keys
        st = torch.load(os.path.join(args.resume, "trainer_state.pt"), weights_only=False)
        opt.load_state_dict(st["opt"]); step = st["step"]
        log(f"resumed from {args.resume} at step {step}")

    tb, mf = None, None
    if RANK == 0:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(os.path.join(args.out, "tb"))
        except Exception:
            tb = None
        mf = open(os.path.join(args.out, "metrics.jsonl"), "a")

    def save(tag):
        d = os.path.join(args.out, f"ckpt-{tag}")
        if RANK == 0:
            model.save_pretrained(d)
            torch.save({"opt": opt.state_dict(), "step": step, "args": vars(args)},
                       os.path.join(d, "trainer_state.pt"))
            log(f"saved {d}")
        if WORLD > 1:
            dist.barrier()

    model.train()
    cache_ep, cache_b, stop = None, None, False
    while step < total and not stop:
        tstep = time.time()
        ep, bi = plan[step]
        if cache_ep != ep:
            cache_ep, cache_b = ep, epoch_batches(ep)
        batch = [data[i] for i in cache_b[bi]]
        ep_end = bi == steps_per_epoch - 1
        mine = pack(batch, WORLD)[RANK] if WORLD > 1 else batch
        # global denominator over the whole batch (all ranks)
        n_tok_local = sum(len(b["tgt_pos"]) for b in mine)
        if args.loss_norm == "token":
            denom = sum(len(b["tgt_pos"]) for b in batch)
        else:
            denom = len(batch) * max(1, n_tok_local)
        loss_sum, tok_sum, seq_tok = 0.0, 0, 0
        torch.cuda.reset_peak_memory_stats(device)
        for b in mine:
            ids = b["ids"].to(device)[None]
            out = base.model(input_ids=ids, use_cache=False)
            h = out.last_hidden_state[0]
            pos = b["tgt_pos"].to(device)
            hs = h.index_select(0, pos - 1)
            tg = ids[0].index_select(0, pos)
            ls = chunked_ce(hs, lm_head, tg, args.ce_chunk)
            (ls / denom).backward()
            del out, h, hs
            loss_sum += ls.item(); tok_sum += len(pos); seq_tok += ids.shape[1]
            if args.bench:
                print(f"  [r{RANK}] sample {b['id']} T={ids.shape[1]} loss_tok={len(pos)} "
                      f"loss={ls.item()/len(pos):.4f} "
                      f"peak={torch.cuda.max_memory_allocated(device)/2**30:.1f}G", flush=True)
        if WORLD > 1:
            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            stats = torch.tensor([loss_sum, tok_sum, seq_tok], dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            loss_sum, tok_sum, seq_tok = stats[0].item(), int(stats[1].item()), int(stats[2].item())
            pk = torch.tensor([torch.cuda.max_memory_allocated(device)], dtype=torch.float64, device=device)
            dist.all_reduce(pk, op=dist.ReduceOp.MAX)
            peak_max = pk[0].item()
        else:
            peak_max = torch.cuda.max_memory_allocated(device)
        gn = torch.nn.utils.clip_grad_norm_(trainable, args.clip).item()
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        skipped = not (math.isfinite(gn) and math.isfinite(loss_sum))
        if skipped:
            log(f"WARNING non-finite loss/grad at step {step+1}; skipping update")
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        dt = time.time() - tstep
        rec = {"step": step, "epoch": round(ep + (bi + 1) / steps_per_epoch, 3),
               "loss": loss_sum / max(1, tok_sum), "lr": lr, "grad_norm": gn, "skipped": skipped,
               "n_samples": len(batch), "per_rank_samples": len(mine),
               "loss_tokens": tok_sum, "seq_tokens": seq_tok, "step_time": round(dt, 2),
               "tok_per_s": round(seq_tok / dt, 1),
               "peak_mem_gb": round(peak_max / 2**30, 1),
               "peak_mem_gb_r0": round(torch.cuda.max_memory_allocated(device) / 2**30, 1),
               "elapsed": round(time.time() - t_start), "time": time.time()}
        if RANK == 0:
            mf.write(json.dumps(rec) + "\n"); mf.flush()
            if tb:
                for k in ["loss", "lr", "grad_norm", "step_time", "tok_per_s"]:
                    tb.add_scalar(f"train/{k}", rec[k], step)
                tb.flush()
            print(json.dumps(rec), flush=True)
        if (args.save_every and step % args.save_every == 0) or ep_end or step == total:
            save(f"{step}")
        if args.time_budget and (time.time() - t_start) + dt * 1.5 > args.time_budget:
            log(f"time budget {args.time_budget}s nearly reached at step {step}; stopping")
            stop = True
    save(f"final-step{step}")
    if tb:
        tb.close()
    if WORLD > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
