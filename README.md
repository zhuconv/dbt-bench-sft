# dbt-bench-sft

The rejection-sampling fine-tuning pipeline behind **lora-rs-v1**, a LoRA adapter for
[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) trained on the model's own
successful agent runs on the training tasks of [dbt-bench](https://github.com/zhuconv/dbt-bench):
dbt (data build tool) project tasks from ADE-bench, Spider2-DBT and data-eng-bench, run with the
Qwen Code agent under Harbor.

The base model ran each of the 49 training tasks 16 times; the 194 successful runs (the task's
verifier passed, and for data-eng-bench a light audit too) became 218 multi-turn samples; a LoRA was trained on them for 3 epochs; the adapter was then served by vLLM and
evaluated on test tasks. This repository holds the code of every step after the runs, the exact
arguments, the training log, and the notes of the run. It starts from two Hugging Face repos, so
nothing here needs the cluster it ran on:

- dataset [lanczos/dbt-bench-train-rollouts-v1](https://huggingface.co/datasets/lanczos/dbt-bench-train-rollouts-v1):
  all 784 runs as SFT samples with their labels (the 218 training samples among them);
- adapter [lanczos/Qwen3.6-35B-A3B-dbt-bench-LoRA](https://huggingface.co/lanczos/Qwen3.6-35B-A3B-dbt-bench-LoRA):
  the trained weights, with peft names (root) and vLLM names (`vllm/`).

Both are private for now; you need to be granted access and to log in (`hf auth login` or
`HF_TOKEN`). Neither weights nor data are stored here.

## Results

eval-test-v1: 7 of the 17 test tasks (their `next-v1` versions), 8 runs per task for each model, the
same server seeds for both, one run per server at a time, Harbor 0.25.0 and Qwen Code 0.26.5 on
GB200. A success is a run that passes the task's own verifier.

| Task | Base | With adapter |
|---|---|---|
| data-eng-bench customer-risk-scoring | 0/8 | 3/8 |
| data-eng-bench fix-email-attribution\* | 2/8 | 2/8 |
| data-eng-bench fix-multi-touch-attribution\* | 0/8 | 0/8 |
| Spider2 marketo001 | 3/8 | 8/8 |
| Spider2 recharge002 | 0/8 | 0/8 |
| Spider2 shopify002 | 6/8 | 7/8 |
| Spider2 tickit001 | 6/8 | 8/8 |
| **All 7 tasks** | **17/56** | **28/56** |
| **Without the two starred tasks** | **15/40** | **26/40** |

Read it with these caveats:

- **Small.** 7 tasks, 8 runs each; the other 10 test tasks had no task package on the evaluation
  cluster.
- **Two tasks measure the environment.** \*There the task containers could not download dbt packages,
  which blocked almost every run of both models, so the comparison leaves them out.
- **The p-value is optimistic.** Fisher's exact test on 15/40 against 26/40 gives p = 0.025
  (two-sided), treating the 40 runs as independent although they cluster in 5 tasks; most of the
  gain comes from the 4 Spider2 tasks, above all marketo001.
- **What was evaluated is the adapter as vLLM applies it.** In vLLM (bf16) the adapter keeps about
  91% of its effect: on a fixed 4,096-token window it moves the summed log-probability by −359.4,
  against −397.0 in transformers + peft (merged bf16 weights: −362.7).
- **An offline proxy did not predict the gain.** On held-out base-model runs the adapter lowers the
  per-token NLL by 10–12%, about as much on failed runs as on successful ones.

`python eval/summarize.py` recomputes the totals and p-values from `eval/eval-test-v1.json`;
[eval/README.md](eval/README.md) describes the serving and the protocol.

## Pipeline

```
 dbt-bench GPU kit, campaign rollouts-train-v1: 49 train tasks x 16 runs = 784 Harbor trials
   |  Qwen Code 0.26.5 + Harbor 0.25.0, vLLM 0.19.0, 8x GB200, temperature 0.6 / top-p 0.95 / top-k 20
   v
 raw trials (agent/openai-requests/)  +  labels: native verifier; data-eng-bench audit -> joint_after
   |  sft/build_sft_samples_v1.py (sft/build_samples.sh): keep 194 runs, split at context
   |  compressions, drop subagent / summary / retried turns
   v
 samples: 218 conversations  ==  the in_lora_rs_v1 rows of the Hugging Face dataset
   |  sft/fetch_samples.py  <-- start here
   v
 sft/convert.py: render once with the model's chat template, loss on every assistant turn
   v
 train.jsonl: 218 rows, 11,387,545 tokens, 2,366,405 loss tokens   (checks: sft/check_spans.py,
   |                                                                 train/check_batches.py)
   |  train/run_train.sh -> train/train.py: torchrun on 4x GB200, LoRA r32, 42 steps, 1,772 s
   v
 peft adapter: base_model.model.model.layers.N...                    = adapter repo, root
   |  adapter/rename_adapter_for_vllm.py
   v
 vLLM adapter: base_model.model.language_model.model.layers.N...     = adapter repo, vllm/
   |  eval/serve_vllm.sh, eval/check_vllm_adapter.py; Harbor through the GPU kit
   v
 eval-test-v1: 7 test tasks x 8 runs per model: base 17/56, adapter 28/56
```

### The runs and their labels

- 49 training tasks of split `v3-s2-frozen-2026-11-17` (ADE 11, data-eng-bench 26, Spider2 12),
  16 runs each = 784 runs, with Qwen Code 0.26.5 under Harbor 0.25.0 in Apptainer task
  containers. vLLM 0.19.0 served the model on 8 GB200 GPUs in throughput mode (max_num_seqs 16,
  8 concurrent trials per server), temperature 0.6, top-p 0.95, top-k 20, up to 32,768 output
  tokens per turn and 131,072 tokens of context.
- The runs used the dbt-bench GPU kit [`gpu-kit-v1.tar`](https://github.com/zhuconv/dbt-bench/releases/download/handoff-v1-20261117/gpu-kit-v1.tar)
  (campaign `rollouts-train-v1`), attached with the task archives to release
  [`handoff-v1-20261117`](https://github.com/zhuconv/dbt-bench/releases/tag/handoff-v1-20261117)
  of zhuconv/dbt-bench.
- Labels: `native` is the task's own verifier. data-eng-bench runs also went through a light audit
  of the saved database, project and agent log against the task's expected results; `joint_after` is
  1 when both pass. The audit's scorer is private; its outputs are in the dataset. The kept rule:
  `joint_after` for data-eng-bench, `native` for ADE and Spider2.

| | ADE | data-eng-bench | Spider2 | Total |
|---|---|---|---|---|
| runs | 176 | 416 | 192 | 784 |
| runs passing the verifier | 35 | 113 | 86 | 234 |
| runs kept | 35 | 73 | 86 | 194 |
| samples kept (one per context segment) | 35 | 83 | 100 | 218 |

The 218 samples hold 11.4 M tokens, of which 2.37 M are model output and carry the loss; the longest
has 99,270 tokens, so nothing is truncated at 131,072.

## Hardware and versions

| Step | Hardware | Software |
|---|---|---|
| runs (rollouts) | 8× GB200, aarch64, Apptainer | Harbor 0.25.0, Qwen Code 0.26.5, vLLM 0.19.0 |
| samples, tokenization, checks | any CPU | Python 3.12, transformers 5.23.0, tokenizers 0.23.3 (`requirements/sft.txt`) |
| training | one node, 4× GB200 186 GB, aarch64 | Python 3.12.12, torch 2.10.0+cu128, transformers 5.23.0, peft 0.21.3, accelerate 1.16.0, flash-linear-attention 0.6.0, Triton 3.6.0 (`requirements/train.txt`, full freeze in `train-freeze-aarch64.txt`) |
| serving, evaluation | 1 GB200 per server | vLLM 0.19.0 (`requirements/vllm.txt`), Harbor 0.25.0, Qwen Code 0.26.5 |
| base model | | `Qwen/Qwen3.6-35B-A3B`, revision `995ad96eacd98c81ed38be0c5b274b04031597b0` |

## Reproduce

Clone this repository and run everything from its root. Steps 1–2 take a few minutes on a CPU.

### 1. Training samples

```bash
pip install -r requirements/sft.txt
hf auth login                     # or export HF_TOKEN=...; the dataset is private for now
python sft/fetch_samples.py -o work/samples.jsonl
```

This downloads `data/samples.jsonl` of the dataset (233 MB; sha256 `e693e0f0be80cf46b75cff67023094f1ad3bfc7a86c57c82dda6104ba62dc9ba`),
keeps the 218 rows with `in_lora_rs_v1`, restores the two label fields the builder wrote, and writes
them in the order of the training file (`train/lora-rs-v1/sample-order.txt`). The order matters:
`train.py` shuffles row indices with a fixed seed. `--limit 3` streams only the first rows, for a
quick look. To build samples from raw Harbor trials instead, see [sft/README.md](sft/README.md),
which also gives every rendering rule.

### 2. Tokenization and loss spans

```bash
hf download Qwen/Qwen3.6-35B-A3B config.json tokenizer.json tokenizer_config.json vocab.json \
  merges.txt chat_template.jinja --revision 995ad96eacd98c81ed38be0c5b274b04031597b0 \
  --local-dir base-tokenizer                                   # 23 MB, no weights
python sft/convert.py work/samples.jsonl -o work/train.jsonl --model base-tokenizer
python sft/check_spans.py work/samples.jsonl work/train.jsonl --model base-tokenizer
python train/check_batches.py work/train.jsonl train/lora-rs-v1/metrics.jsonl
```

`convert.py` renders each sample once with the model's `chat_template.jinja` (tools passed, thinking
as the template keeps it) and marks one loss span per assistant turn: from after
`<|im_start|>assistant\n<think>\n` through `<|im_end|>`. Expected:

- `convert.py`: 218 rows, 11,387,545 tokens, 2,366,405 loss tokens, p50 48,417 / p90 87,411 /
  max 99,270 tokens, as in the training run;
- `check_spans.py`: every span decodes to exactly its assistant turn and the last one to the sample's
  `target_text` + `<|im_end|>`;
- `check_batches.py`: replays `train.py`'s batch plan and matches the logged samples, sequence tokens
  and loss tokens of all 42 steps ("42 match the log"), so this `train.jsonl` has the rows, order and
  tokenization of the run;
- sha256 of `work/samples.jsonl` `d662ab32d3a85d45c92b0afc41db42cccf549f51f582114edf96e531629ccdd6`
  and of `work/train.jsonl` `d778db100cf60ed65af39f14d98d731487fa60f18ac0440df7f6f6e0365926f0`.

### 3. LoRA training

`train.py` keeps a full bf16 copy of the model (72 GB) on every GPU and trains on sequences of up
to 99k tokens: the run peaked at 101.2 GB per GPU (110.3 GB in a smoke test with four ~125k-token
samples). It needs GPUs of that size, such as GB200 (186 GB); it does not shard the model, so it will
not fit 80 GB GPUs as it is.

```bash
VENV=.venv-train bash requirements/install_train_env.sh      # needs uv; Python 3.12, torch 2.10.0+cu128
source .venv-train/bin/activate
hf download Qwen/Qwen3.6-35B-A3B --revision 995ad96eacd98c81ed38be0c5b274b04031597b0 \
  --local-dir /local/disk/Qwen3.6-35B-A3B                    # 72 GB; node-local disk loads fastest
export MODEL_SNAPSHOT=/local/disk/Qwen3.6-35B-A3B
python train/test_fla.py 256 4096 16384                       # optional: linear-attention kernels vs reference
bash train/run_train.sh lora-rs-v1 --data work/train.jsonl \
  --epochs 3 --global-batch 16 --lr 1e-4 --warmup 5 --min-lr-ratio 0.1 --clip 1.0 --wd 0 \
  --rank 32 --alpha 64 --dropout 0 --targets attn,linear_attn,shared_expert \
  --max-len 131072 --ce-chunk 2048 --moe-chunk 16384 --save-every 8 --seed 0 --time-budget 23400
```

These are the arguments of lora-rs-v1 (`train/lora-rs-v1/args.json`; all but `--data` and
`--time-budget` are `train.py`'s defaults). The run writes `runs/lora-rs-v1/metrics.jsonl` and
checkpoints `ckpt-8/14/16/24/28/32/40/42` and `ckpt-final-step42` (epochs end at steps 14, 28 and
42). Compare with `train/lora-rs-v1/metrics.jsonl`: mean loss per epoch 0.1072, 0.0918, 0.0856;
1,772 s on 4× GB200. A backup run on H100 GPUs with an earlier single-node trainer gave the same
step-1 loss to 8 decimals and stayed within about 1% over the first 14 steps, so expect small
per-step drift, not identical numbers. The run notes are in [docs/run-notes.md](docs/run-notes.md).

What `train.py` does: 4-way data parallel without the DDP wrapper (the LoRA gradients are summed
by hand); the loss is averaged over the loss tokens of the whole global batch of 16 samples;
gradient checkpointing per layer, cross-entropy in chunks on assistant positions only, and the routed
experts run in 16,384-token chunks. LoRA r 32, alpha 64, dropout 0 on the q/k/v/o projections of the
10 full-attention layers, `in_proj_qkv`, `in_proj_z` and `out_proj` of the 30 linear-attention
layers, and the shared-expert gate/up/down projections of all 40 layers: 38.3 M trainable
parameters. Learning rate 1e-4, 5 warm-up steps, cosine to 1e-5; 3 epochs of 14 steps = 42 steps.

### 4. The adapter for vLLM

```bash
python adapter/rename_adapter_for_vllm.py runs/lora-rs-v1/ckpt-final-step42 runs/lora-rs-v1-vllm
```

**The key-name pitfall.** `train.py` loads the text-only class `Qwen3_5MoeForCausalLM`, so peft saves
the adapter as `base_model.model.model.layers.N.<module>.lora_{A,B}.weight`. vLLM serves this
checkpoint with the multimodal class, whose modules are `language_model.model.layers.N…`. Given
peft's names, vLLM matches no module, still logs "Loaded new LoRA adapter", prints no warning, and
serves the base model unchanged: base and adapter log-probs were bit-identical. The script rewrites
the names to `base_model.model.language_model.model.layers.N…` in a copy; the Hugging Face adapter
ships both (root: peft names for transformers + peft; `vllm/`: renamed). Always check a live
server with `eval/check_vllm_adapter.py`.

Optional, as in [docs/merge-precision.md](docs/merge-precision.md): `adapter/merge_lora.py` merges
the adapter into the bf16 shards, `merge_precision.py` measures how much of each delta survives bf16
rounding, `verify_merge.py` compares logits of base, base + peft and merged weights,
`pick_window.py` + `ref_logprobs.py` (transformers) and `lora_runtime_test.sh` + `vllm_logprobs.py`
(vLLM) score one fixed token window on every path, and `vllm_smoke_merged.sh` loads merged weights in
vLLM.

### 5. Serving and evaluation

```bash
pip install -r requirements/vllm.txt                         # vllm==0.19.0
ADAPTER_DIR=runs/lora-rs-v1-vllm bash eval/serve_vllm.sh      # or the adapter repo's vllm/ folder
python eval/check_vllm_adapter.py --port 8000                 # in another shell, once it is up
```

The server exposes the adapter as `qwen3.6-35b-a3b`, the name the Qwen Code agent requests, and the
base model as `qwen3.6-35b-a3b-base`, on one GPU of 80 GB or more. The evaluation itself ran
Harbor trials through the dbt-bench GPU kit; [eval/README.md](eval/README.md) gives the protocol,
the server seeds and the exact server command. For transformers + peft instead of vLLM, see
`eval/load_peft.py`.

## Known issues

- One training sample has a tool call recorded with empty arguments (`{}`) although the model wrote
  a command (the agent's parser failed): `deb__dbt-weekly-sales-growth__XBhM2iH`, segment 0. It was
  trained on (3 times in 3 epochs); a builder for a next round should drop or mask such turns.
- 66 of 5,533 training turns differ from the server's own token count by a few tokens (277 tokens,
  0.0117% of the loss tokens), mostly whitespace the tool parser normalized away
  ([docs/verify-gate.md](docs/verify-gate.md)).
- vLLM's LoRA path is not bitwise reproducible between runs.

## Repository layout

```
requirements/  sft.txt (CPU), train.txt + install_train_env.sh + train-freeze-aarch64.txt, vllm.txt, peft.txt
sft/           fetch_samples.py  convert.py  check_spans.py       start from the Hugging Face dataset
               build_sft_samples_v1.py  build_all_samples.py  build_samples.sh  verify_full.py
                                                                  from raw Harbor trials
train/         train.py  run_train.sh  env.sh  check_batches.py  test_fla.py
               lora-rs-v1/  args.json  metrics.jsonl  sample-order.txt
adapter/       rename_adapter_for_vllm.py  merge_lora.py  merge_precision.py  verify_merge.py
               pick_window.py  ref_logprobs.py  vllm_logprobs.py  lora_runtime_test.sh  vllm_smoke_merged.sh
eval/          README.md  eval-test-v1.json  summarize.py  serve_vllm.sh  check_vllm_adapter.py  load_peft.py
docs/          run-notes.md  verify-gate.md  merge-precision.md
```

## License

The code and documentation in this repository are licensed under the Apache License 2.0
(`LICENSE`), as is [zhuconv/dbt-bench](https://github.com/zhuconv/dbt-bench). The dataset and the
adapter on Hugging Face are not covered by it: they derive from tasks whose data carry different
licenses, and their own licenses are not decided yet (see their pages).
