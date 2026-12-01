# eval/: serving the adapter and the eval-test-v1 evaluation

| File | What it is |
|---|---|
| `eval-test-v1.json` | per-task results and settings: task versions, archive and image hashes, Harbor Hub job links |
| `summarize.py` | recomputes the totals and Fisher's exact test from that file (standard library) |
| `serve_vllm.sh` | serves the base model with the adapter applied by vLLM 0.19.0, with the evaluation's flags |
| `check_vllm_adapter.py` | asks a running server for log-probs under the base and the adapter names; fails if they are identical |
| `load_peft.py` | loads the base + adapter in transformers + peft, checks the adapter changes the model, optionally generates |

## What was evaluated

- **Tasks**: 7 of the 17 test-split tasks of split `v3-s2-frozen-2026-11-17`, the ones whose task
  packages and images were on the evaluation cluster, all in their `next-v1` versions:
  data-eng-bench customer-risk-scoring, fix-email-attribution and fix-multi-touch-attribution;
  Spider2 marketo001, recharge002, shopify002 and tickit001. The task archives are attachments of
  release [`handoff-v1-20261117`](https://github.com/zhuconv/dbt-bench/releases/tag/handoff-v1-20261117)
  of zhuconv/dbt-bench; `eval-test-v1.json` lists their file names and sha256.
- **Arms**: the base model (campaign `eval-test-v1-base`) and the base with the adapter
  (`eval-test-v1-lora`, the checkpoint of step 42), 8 attempts per task each.
- **Harness**: Harbor 0.25.0 with Qwen Code 0.26.5 in Apptainer task containers, vLLM 0.19.0 on
  NVIDIA GB200 (aarch64), through the dbt-bench GPU kit
  ([`gpu-kit-v1.tar`](https://github.com/zhuconv/dbt-bench/releases/download/handoff-v1-20261117/gpu-kit-v1.tar)
  in the same release). The two evaluation campaigns were defined on top of the kit after its
  release and are not in the tarball; their settings are below.
- **Protocol**: one Harbor trial per server at a time (`--max-num-seqs 1`, Harbor concurrency 1),
  no automatic retries; one batch per task, each on its own vLLM server with a fixed server seed.
  Both arms used the same seeds.
- **Sampling** (server defaults, `--override-generation-config`): temperature 0.6, top_p 0.95,
  top_k 20, min_p 0, presence_penalty 0, repetition_penalty 1.0. The client sends temperature 0.6,
  top_p 0.95, `max_tokens` 32,768 and `enable_thinking: true`; context up to 131,072 tokens.
- **Score**: native, the task's own verifier; a run with reward 1.0 is a success.

| Task | Server seed |
|---|---|
| deb__dbt-customer-risk-scoring | 678624007 |
| deb__dbt-fix-email-attribution | 4192451049 |
| deb__dbt-fix-multi-touch-attribution | 4265437116 |
| spider2__marketo001 | 2462916632 |
| spider2__recharge002 | 2049765479 |
| spider2__shopify002 | 1649721031 |
| spider2__tickit001 | 839077681 |

## Results

```
$ python eval/summarize.py
task                                            base  adapter  blocked
deb__dbt-customer-risk-scoring                  0/8      3/8
deb__dbt-fix-email-attribution                  2/8      2/8   yes
deb__dbt-fix-multi-touch-attribution            0/8      0/8   yes
spider2__marketo001                             3/8      8/8
spider2__recharge002                            0/8      0/8
spider2__shopify002                             6/8      7/8
spider2__tickit001                              6/8      8/8
all        base 17/56 (30%)  adapter 28/56 (50%)  Fisher two-sided p = 0.053
unblocked  base 15/40 (38%)  adapter 26/40 (65%)  Fisher two-sided p = 0.025
```

On that cluster the task containers could not download dbt packages, which blocked almost every run
of the two starred data-eng-bench tasks for both models, so the main comparison leaves them out:
15/40 against 26/40. Fisher's test treats the 40 runs as independent although they come from 5
tasks, so it overstates the certainty; most of the gain is on the Spider2 tasks, above all
marketo001.

## How the adapter was served

vLLM applied the adapter at run time; the base snapshot was not modified, so both arms read the same
weights. The server of an adapter batch (from its recorded command line, with local paths replaced):

```
vllm serve <base snapshot, revision 995ad96eacd98c81ed38be0c5b274b04031597b0> \
  --served-model-name qwen3.6-35b-a3b-base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 131072 --gpu-memory-utilization 0.90 --max-num-seqs 1 \
  --language-model-only --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --enable-prefix-caching --enable-log-requests --generation-config vllm \
  --enable-lora --max-lora-rank 32 --max-loras 1 \
  --lora-modules qwen3.6-35b-a3b=<adapter with vLLM tensor names> \
  --override-generation-config '{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}' \
  --seed <server seed>
```

`serve_vllm.sh` runs the same command from the Hub (`ADAPTER_DIR` = the adapter repo's `vllm/`
folder; extra arguments such as `--seed 2462916632 --enable-log-requests` are passed on to `vllm
serve`).

- **The adapter takes the model name the agent requests**, `qwen3.6-35b-a3b`; the base on the same
  server is `qwen3.6-35b-a3b-base`. dbt-bench's protocol check fixes the client's model name, so the
  adapter could not get a new one.
- **Tensor names.** peft saved the adapter against the text-only class, `base_model.model.model.layers.N…`.
  vLLM serves this checkpoint with the multimodal class (`language_model.model.layers.N…`), matches
  none of those names, logs "Loaded new LoRA adapter" anyway, prints no warning and serves the base
  model unchanged. `adapter/rename_adapter_for_vllm.py` writes a copy with
  `base_model.model.language_model.model.layers.N…`; that copy is the adapter repo's `vllm/` folder.
  `serve_vllm.sh` refuses a folder with the wrong names.
- **Probe the live server.** Once the adapter server was up, a read-only `prompt_logprobs` probe
  confirmed that the adapter name differs from the base (mean |Δ log-prob| 0.449 per token), and the
  trials' requests carried the LoRA request. `check_vllm_adapter.py` is that probe. The 4 probe
  requests are why the recorded `model_requests_outside_trials: 0` of that server is not accurate
  (it was 4).
- **Fidelity.** In vLLM (bf16) the adapter keeps about 91% of its effect: on a fixed 4,096-token
  window it moves the summed log-probability by −359.4, against −397.0 in transformers + peft
  (merged bf16 weights: −362.7). See [docs/merge-precision.md](../docs/merge-precision.md).
- **Not bitwise reproducible.** vLLM's LoRA path varies between two runs by a mean |Δ log-prob| of
  0.359 per token, 80% of the adapter's 0.449. At temperature 0.6 with 8 samples per task this is
  far below the sampling noise of the success rates, but it means the shared seeds pair the runs on
  the base side only, so the two arms are compared as independent proportions, not as pairs.

## Reproducing

1. Get the dbt-bench GPU kit and the 7 task archives from release `handoff-v1-20261117` and follow
   the kit's README (installation, model download, task images). The kit pins Harbor 0.25.0, Qwen
   Code 0.26.5, vLLM 0.19.0 and the model revision.
2. Get the adapter's `vllm/` folder:
   `hf download lanczos/Qwen3.6-35B-A3B-dbt-bench-LoRA vllm/adapter_config.json vllm/adapter_model.safetensors --local-dir lora`.
3. For each task, serve with the flags above (or `ADAPTER_DIR=lora/vllm bash eval/serve_vllm.sh
   --seed <seed> --enable-log-requests`), check the server with `python eval/check_vllm_adapter.py`,
   and run 8 Harbor trials of the task, one at a time, against `qwen3.6-35b-a3b`. For the base arm,
   serve the base model under `qwen3.6-35b-a3b` without `--enable-lora`.
4. Count runs with verifier reward 1.0 per task and compare with `eval-test-v1.json`.

The Harbor Hub job links in `eval-test-v1.json` are private to the Hub organization that ran the
evaluation.
