# Applying the adapter: bf16 merge vs vLLM at run time

Written in two parts on 2026-11-18. Part 1 found that merging the adapter into bf16 weights distorts
it as much as the adapter itself changes the model; part 2 added the missing control (how much
switching from transformers to vLLM changes the same weights) and reversed the conclusion: both
deployment paths keep about 91% of the adapter's effect. The evaluation used vLLM with the adapter
applied at run time.

| Numbers | Script |
|---|---|
| the merge and its checks | `adapter/merge_lora.py` |
| bf16 rounding of each delta | `adapter/merge_precision.py` |
| logits, base / peft / merged (part 1) | `adapter/verify_merge.py` |
| fixed window | `adapter/pick_window.py` |
| per-token log-probs in transformers (part 2) | `adapter/ref_logprobs.py` |
| per-token log-probs in vLLM (part 2) | `adapter/lora_runtime_test.sh` → `adapter/vllm_logprobs.py` |

## Part 1: merging into bf16 loses a large part of the adapter

### The merge itself is correct

- Each of the 250 LoRA modules maps to exactly one base tensor, one to one, none missing; all shapes
  agree.
- Every output tensor is exactly `bf16(W_base + 2·B@A)` (`torch.equal` is True).
- Tensor names, shapes, dtypes, shard split and `model.safetensors.index.json` are identical to the
  base's (the index has the same sha256).
- The key mapping is handled: the adapter has `base_model.model.model.layers.N…` (the text-only
  class, no `language_model`), the base checkpoint `model.language_model.layers.N…`.
- The adapter's coverage matches `layer_types` in `config.json`: the full-attention layers are
  exactly [3, 7, …, 39] (10 layers, `self_attn`), the other 30 are `linear_attn`, and
  `shared_expert` covers all 40.

### The problem: the delta is as small as one bf16 step

bf16's relative step is 2^-8 = 0.0039. This adapter's `‖delta‖/‖W‖`:

| Group | Modules | `‖delta‖/‖W‖` p50 | rounding error / `‖delta‖` p50 | p90 | max |
|---|---|---|---|---|---|
| all | 250 | 0.00516 | **0.3055** | 0.4560 | 0.4853 |
| linear_attn | 90 | 0.00382 | 0.3920 | 0.4693 | 0.4853 |
| self_attn | 40 | 0.00419 | 0.3602 | 0.4562 | 0.4842 |
| shared_expert | 120 | 0.00788 | 0.2024 | 0.2679 | 0.2923 |

Rounding `W + delta` to bf16 distorts the median module's delta by **31%** of its norm, and up to
**49%** in linear_attn and self_attn, whose relative deltas (0.38–0.42%) are almost exactly one bf16
step. shared_expert does better because its delta is relatively larger (0.79%).

### On the logits: base, base + peft adapter, merged

Same input on three paths: the base alone, the base with the peft adapter (the training path), and
the merged weights. 4,096 tokens each, taken from the **tail** of a sample, one sample per
benchmark. (The first ~4k tokens of these samples are identical across runs, the shared system
prompt and tool definitions, so a head window tests a single input; the first attempt made that
mistake.)

| Comparison | mean abs logit diff | KL (nats) | argmax agreement |
|---|---|---|---|
| adapter effect: peft vs base | 0.550 / 0.666 | 0.581 / 1.568 | 88.1% / 75.3% |
| **merge error: merged vs peft** | **0.313 / 0.516** | **0.461 / 1.285** | 89.8% / 78.1% |
| merged effect: merged vs base | 0.555 / 0.676 | 0.601 / 1.577 | 88.2% / 75.2% |

(Two samples from different benchmarks; mean |logit| is about 2.6–2.7 for scale.)

**Merge error / adapter effect: 0.57–0.78 in mean abs diff, 0.79–0.88 in KL.**

The peft path does load the adapter: merged-vs-base and peft-vs-base are almost equal (0.555 vs
0.550, KL 0.601 vs 0.581); without the adapter, peft-vs-base would be near 0. Both paths change the
model by the same amount and differ in direction: from |a| ≈ |b| and |a − b| ≈ 0.78|a|, the cosine
between the merged change and the adapter's change is about 0.70, i.e. the merge keeps about 70% of
the direction plus rounding noise of the same size.

### Options considered

1. **Do not merge; let vLLM apply the adapter at run time.** This avoids the rounding of the merge.
   Feasibility unknown at that point: the targets include `linear_attn.in_proj_qkv / in_proj_z /
   out_proj` and `shared_expert.{gate,up,down}_proj`, which vLLM's LoRA layers and
   `packed_modules_mapping` must support, and the benchmark kit must pass `--enable-lora
   --lora-modules`.
2. **Merge in fp32 and serve with `--dtype float32`.** The note estimated 288 GB of weights (at 4
   bytes per parameter it is about 140 GB), more than one GB200's 186 GB once the KV cache is added,
   so tensor parallelism over 2–4 GPUs, and a fair comparison would need the base in fp32 as well.
   Too costly for that night.
3. **Accept the merge.** The merged model is a consistent bf16 model and base (bf16) vs merged
   (bf16) is a fair comparison, but it is not exactly the trained model. If deployment merges into
   bf16 anyway, the merged model is the real deliverable.

The recommendation was to test option 1 first.

## Part 2: with the engine's own noise as control, both paths are usable

The missing control: how much does switching the inference engine alone change the log-probs?

One fixed window, the tail 4,096 tokens of `deb__dbt-customer-churn-cohorts__634MXzZ#seg0`
(`pick_window.py`: the first data-eng-bench row of `train.jsonl` with at least 4,096 tokens; both
sides read the same file). Per-token `log P(tok_i | tok_0..i-1)`, n = 4,095.

| Path | Σ logp | mean | ppl |
|---|---|---|---|
| local_base (transformers, base) | −10047.69 | −2.4536 | 11.631 |
| local_peft (transformers, base + peft adapter) | −10444.65 | −2.5506 | 12.815 |
| local_merged (transformers, merged weights) | −10410.44 | −2.5422 | 12.708 |
| vllm_base (vLLM 0.19, base) | −10015.21 | −2.4457 | 11.539 |
| vllm_lora (vLLM 0.19, base + run-time adapter) | −10374.58 | −2.5335 | 12.597 |

| Comparison | mean \|Δlogp\| | max \|Δ\| | mean Δ | Σ Δ |
|---|---|---|---|---|
| **vllm_base vs local_base (same weights)** | **0.33425** | 21.09 | +0.008 | +32.5 |
| vllm_lora vs local_peft | 0.42072 | 18.62 | +0.017 | +70.1 |
| local_merged vs local_peft | 0.40795 | 21.34 | +0.008 | +34.2 |
| **local_peft vs local_base (the adapter's effect)** | **0.48720** | 20.49 | −0.097 | **−397.0** |
| vllm_lora vs vllm_base | 0.45151 | 17.64 | −0.088 | **−359.4** |
| local_merged vs local_base | 0.47789 | 20.48 | −0.089 | **−362.7** |

1. **The noise floor is 0.334.** The same bf16 weights in vLLM instead of transformers differ by a
   mean |Δlogp| of 0.334 (max 21.1), already 69% of the adapter's own effect (0.487). The distance
   from transformers + peft alone therefore overstates the problem badly.
2. **The merge error (0.408) is only slightly above that floor.** Part 1's "57–88% of the adapter's
   effect" was measured correctly, but without the control its conclusion was too strong.
3. **The run-time adapter is not more faithful than the merge**: vllm_lora vs local_peft is 0.421,
   local_merged vs local_peft 0.408. Served by vLLM, both are about equally far from the trained peft
   model, and the gap comes mostly from the engine and its kernels, not from bf16 rounding.
4. **The direction and the aggregate effect survive.** The adapter moves this window's total log-prob
   by Σ Δ = −397.0; the merged weights by −362.7 (**91%**), the vLLM run-time adapter by −359.4
   (**91%**). The two deployment paths agree and both keep about nine tenths of the effect. (The sign
   is negative only because the window is a tail slice without its context; it does not affect the
   comparison.)
5. max |Δ| is about 20 in every comparison, base vs base included: single large deviations come from
   near-tie positions amplified by kernel nondeterminism, not from the adapter.

### Conclusion

Evaluating the merged bf16 weights (option 3) is acceptable, and options 1 and 3 are numerically
almost the same; part 1's reason to prefer option 1 does not hold, since it is not closer to peft.
Option 1 also works in vLLM 0.19: its Qwen3.5 model declares `SupportsLoRA`, and
`packed_modules_mapping` covers the targets: `qkv_proj: [q_proj, k_proj, v_proj]`,
`gate_up_proj: [gate_proj, up_proj]` and `in_proj_qkvz: [in_proj_qkv, in_proj_z]` (the two
linear-attention targets). The evaluation used option 1, which leaves the base snapshot untouched,
so the base and adapter arms read the same weights from disk.

- **The adapter's tensor names must be renamed for vLLM.** peft saved them against the text-only
  class (`Qwen3_5MoeForCausalLM`): `base_model.model.model.layers.N…`. vLLM serves the checkpoint
  with `Qwen3_5MoeForConditionalGeneration`, whose modules are `language_model.model.layers.N…`.
  With the original names vLLM matches no module and silently serves the base model: the log still
  says "Loaded new LoRA adapter", there is no warning, and base and adapter log-probs are
  bit-identical (Σ logp −10015.21 for both). Renamed to
  `base_model.model.language_model.model.layers.N…` (`adapter/rename_adapter_for_vllm.py`, which
  writes a copy), the adapter takes effect.
- **Are all 250 modules applied?** vLLM does not list them. Indirect but strong evidence is point 4:
  the run-time adapter's shift (−359.4) is about the merged weights' (−362.7), and the merge
  provably contains all 250; had vLLM applied only some (say only `self_attn`), the shift would be
  clearly smaller.
- An unrelated pitfall: vLLM's inductor runs `ninja`, which pip installs next to the `vllm`
  executable. Without that directory on `PATH` the engine fails at start with
  `FileNotFoundError: 'ninja'`.
