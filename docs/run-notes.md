# Run notes: lora-rs-v1

LoRA rejection-sampling fine-tuning of Qwen3.6-35B-A3B on one node with 4× NVIDIA GB200
(186 GB each), 2026-11-18. Translated from the run's own notes; times are the cluster's local time.

## Method

Multi-turn SFT on the model's own successful runs. Only runs with `training_allowed=true`,
`split=train`, not interrupted and with a complete request capture; data-eng-bench (DEB) runs need
`joint_after==1`, ADE and Spider2 runs `native==1`. `joint_after==null` is always excluded (no DEB
run had it this time). Base-model measurement runs and test-task runs are never trained on.

## Data

- Scorer records for campaign `rollouts-train-v1`: 784 records (its completion marker
  `run-log.json` present).
- Builder: `sft/build_sft_samples_v1.py`, sha256
  `643fd891963dd56fca426d550a7feceacde89fad51fd9aeebb766d71881b1895`.
- **194** runs selected (DEB 73 / Spider2 86 / ADE 35); 0 capture directories failed to resolve.
- **218** samples (Spider2 100 / DEB 83 / ADE 35); `convert.py` in = 218, out = 218, none dropped.
- 11,387,545 tokens, of which 2,366,405 are loss tokens.
- Length p50 48,417 / p90 87,411 / p99 98,642 / max 99,270, so `--max-len 131072` truncates nothing.

## Pre-training verify gate

A stratified random sample of 25 runs (ADE 9 / DEB 8 / Spider2 8, seed 0) went through `--render
--verify` under the training venv (transformers 5.23):

- `prompt_exact 626 / prompt_off 0`: the rendered context matches the server token for token, so
  the loss-mask boundaries are right.
- `target_exact 617 / target_off 9` = **1.438%**, above the ~0.4% pass line of the builder's notes.
  All 9 turns are 1–2 tokens *shorter* than the server's count, 12 tokens in all. 6 are explained
  exactly by one trailing newline (the newline after `</tool_call>` that the tool parser normalizes
  away, a known case); for the 3 that are 2 tokens short, a search over 16 template variants matched
  none: the missing tokens are inside the tool-call XML, most likely trailing whitespace of
  multi-line `<parameter>` values normalized by the parser.

**Decision: go ahead.** `prompt_off = 0` shows the context renders token-identically; the 9
differences are all whitespace the tool parser normalizes; later turns re-render the history in that
normalized form anyway, so training on it matches what the model sees of itself in context; 12
tokens against 2.37 M loss tokens is negligible. Details: [verify-gate.md](verify-gate.md).

## Hyper-parameters (the same as the H100 backup run)

rank 32 / alpha 64 / dropout 0 / lr 1e-4 / cosine / warmup 5 / min-lr-ratio 0.1 / clip 1.0 / wd 0.
Targets: `attn, linear_attn, shared_expert`, **not** the routed experts (little data; they cost
memory and speed). Trainable 38,338,560 of 34,698,949,248 parameters = 0.1105%.
3 epochs (adding epochs would have been a change of plan). Global batch 16 → 14 steps per epoch
(the last batch has 10 samples), **42** optimizer steps.

## Implementation

4-way data parallel without the DDP wrapper: every GPU holds a full bf16 copy of the model, and the
LoRA gradients are summed with a manual `all_reduce`. The loss is normalized by the token count of
the whole global batch; samples go to the 4 ranks longest-first (greedy). Gradient checkpointing
(non-reentrant) and a chunked cross-entropy on assistant positions only (`--ce-chunk 2048`); the
routed experts run in 16,384-token chunks, each under its own checkpoint. The weights were read from
a node-local copy of the snapshot: 27 s with 4 ranks reading at once, against about 120 s from the
shared file system.

## Smoke tests on the training node

- fla `chunk_gated_delta_rule`, sm_100 path, T = 256 / 4096 / 16384: forward/backward relative error
  4.3–5.2e-3 (`train/test_fla.py`). `IS_NVIDIA_HOPPER` is False, so the backward branch of fla#640
  that miscomputes on Hopper does not run.
- Four ~125k-token samples, one per GPU: peak **110.3 G / 186 G**, 45.3 s for the step.
- MoE chunking on vs off: bit-identical loss (2.8890910656233455), grad_norm differs by 1.5e-4;
  chunking saves 11.4 G of memory for about 3% more time.
- Throughput on one GPU: ~4,860 tok/s on a 94.6k-token sample, ~2,800 tok/s on 126.7k.

## Checkpoints

Every 8 steps, and always at the end of an epoch (steps 14 / 28 / 42 = epochs 1 / 2 / 3);
`--resume` continues from one. Every epoch's checkpoint was kept for later comparison.
`--time-budget 23400` would have stopped and saved by about 07:37 at the latest, well before the
07:50 deadline and the 08:10 end of the allocation.

## Full verify (194 runs / 5,533 turns, on CPU at `nice -n 15`, 409 s)

| Check | Value |
|---|---|
| prompt_exact / prompt_off | 5,533 / **0** |
| target_exact / target_off | 5,467 / **66** = 1.193% |

No prompt mismatch over the whole set, so the gate's conclusion holds and the loss-mask boundaries
are right. `target_off` is 1.193%, below the sample's 1.438%. Deltas (ours − server): −96 ×1,
−63 ×1, −9 ×1, −5 ×2, −4 ×1, −3 ×7, −2 ×21, −1 ×29, +1 ×3, over 46 runs (DEB 27 / Spider2 22 /
ADE 17). Σ|delta| = **277 tokens**, **0.0117%** of the 2,366,405 loss tokens; 57 of the 66 cases
(|delta| ≤ 2) are the trailing-whitespace kind already accepted.

## Known data defects (kept; not retrained)

1. **A tool call with empty arguments**: `deb__dbt-weekly-sales-growth__XBhM2iH`, segment 0,
   turn 1, delta −63. The turn has 4 tool calls; the 4th, `run_shell_command`, has the literal
   `{}` as `arguments`, although the server's `completion_tokens` (386) show the model did write a
   command: the agent's tool-call parser failed and recorded an empty object. So the target teaches
   a call without parameters at that point. Across all 5,533 turns and 8,103 tool calls it is the
   only empty one, and none failed to parse; over 3 epochs it was seen 3 times. Decision: keep it,
   no retraining; the effect is negligible. Follow-up for the builder: drop or mask a turn whose
   server output is non-empty but whose `arguments` is `{}`.
2. **delta −96**: `spider2__hive001__c2giVMi`, segment 0, turn 7. An `edit` call whose `old_string`
   is a YAML block and `new_string` is empty (a legitimate deletion); the arguments parse fine, so
   this is not case 1. The 96 tokens are in a part the capture does not keep: it has only the
   server's `completion_tokens` count, not the token sequence, so they cannot be located.
3. Three turns with delta **+1** (one token more than the server), the same size as the whitespace
   cases.

## Result: all 42 steps, 01:05 → 01:35, 1,772 s

| Epoch | Mean loss | Mean grad_norm | Loss tokens | Last checkpoint |
|---|---|---|---|---|
| 1 | 0.10718 | 0.1791 | 2,366,405 | `ckpt-14` |
| 2 | 0.09182 | 0.1025 | 2,366,405 | `ckpt-28` |
| 3 | 0.08562 | 0.0944 | 2,366,405 | `ckpt-42` = `ckpt-final-step42` |

(Means over the epoch's 14 steps; `train/lora-rs-v1/metrics.jsonl` has every step.)

- The loss falls monotonically, 0.10718 → 0.09182 → 0.08562 (20.1% below epoch 1). Starting near
  0.1 is what rejection sampling should look like: these are the model's own successful runs.
- Every epoch's loss tokens equal exactly 2,366,405, the dataset total: each epoch saw each of the
  218 samples once.
- 42 steps, no skipped step, no non-finite loss or gradient.
- Learning rate: cosine from 1e-4 down to 1.02e-5 (min-lr-ratio 0.1).
- Peak memory 91.3–101.2 G of 186 G.
- Speed: the first steps took 82–96 s (Triton compilation), later steps mostly 24–51 s.
- `--time-budget 23400` did not trigger (1,772 s used).
- A backup run on H100 GPUs with the same data and hyper-parameters (an earlier single-node
  version of the trainer) agreed: identical step-1 loss to 8 decimals, a drift of a few per mille
  afterwards, at most about 1% over the first 14 steps; epoch-1 mean 0.10729 against 0.10718. It
  was stopped at step 14.

### Checkpoints

`ckpt-8 / 14 / 16 / 24 / 28 / 32 / 40 / 42 / final-step42`: each adapter is 153 MB plus a 307 MB
`trainer_state.pt`, 3.9 G in all. The final checkpoint was checked:

- 500 tensors (250 `lora_A` + 250 `lora_B`), 38,338,560 parameters, all fp32, no non-finite value;
- tensors per target: q/k/v/o 20 each (10 full-attention layers), each of the three
  linear-attention projections 60 (30 layers), each of the three shared-expert projections 80
  (40 layers), the same modules as the H100 run; no router, no routed experts;
- **all 250 `lora_B` moved away from their zero initialization** (mean |lora_B| 3.816e-04), so every
  target module received gradient.

### One post-processing fix

peft records `base_model_name_or_path` as the path the base was loaded from, here the node-local
copy, which exists on that node only; loading the adapter elsewhere fails. In the 9 checkpoints'
`adapter_config.json`, only that field was rewritten to the shared snapshot path (the same files;
their sizes were checked when copied); the weights were not touched. The published adapter has
`base_model_name_or_path: Qwen/Qwen3.6-35B-A3B` and `revision: 995ad96eacd98c81ed38be0c5b274b04031597b0`.
