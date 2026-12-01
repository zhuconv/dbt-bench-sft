# sft/: rollout runs to multi-turn SFT samples

| File | What it does |
|---|---|
| `fetch_samples.py` | Hugging Face dataset → `samples.jsonl` with the 218 lora-rs-v1 samples, in training order |
| `convert.py` | `samples.jsonl` → `train.jsonl`: renders each sample once with the model's chat template, tokenizes it, and records the loss spans |
| `check_spans.py` | checks a `train.jsonl` against its samples: every loss span is exactly one assistant turn, the last one is the target |
| `build_sft_samples_v1.py` | the builder that made lora-rs-v1's samples from raw Harbor trials (byte-identical, sha256 `643fd891963dd56fca426d550a7feceacde89fad51fd9aeebb766d71881b1895`); `convert.py` imports its rendering functions |
| `build_all_samples.py` | the same conversion without the label filter; it built the Hugging Face dataset |
| `build_samples.sh` | the stages that ran on the raw trials: preflight, verify gate, gen, convert (and `verify-full`) |
| `verify_full.py` | per-turn check of the rendering against the server's own token counts, listing every mismatch |

## From the Hugging Face dataset

```bash
pip install -r requirements/sft.txt          # CPU only
hf download Qwen/Qwen3.6-35B-A3B config.json tokenizer.json tokenizer_config.json vocab.json \
  merges.txt chat_template.jinja --revision 995ad96eacd98c81ed38be0c5b274b04031597b0 \
  --local-dir base-tokenizer                  # 23 MB, no weights
python sft/fetch_samples.py -o work/samples.jsonl
python sft/convert.py work/samples.jsonl -o work/train.jsonl --model base-tokenizer
python sft/check_spans.py work/samples.jsonl work/train.jsonl --model base-tokenizer
```

The dataset's 218 rows with `in_lora_rs_v1` are the training samples; `fetch_samples.py` gives them
back the two label fields the builder wrote (`label_field: "joint_after"`, `label`) and puts them in
the order of the training file (`train/lora-rs-v1/sample-order.txt`). `convert.py` then reproduces
the training file: 218 rows, 11,387,545 tokens, 2,366,405 loss tokens, and
`train/check_batches.py` matches all 42 logged optimizer steps (see the main README).

`convert.py` re-checks the lora-rs-v1 selection rule (`selection_ok`) and skips anything else. To
train on another subset of the dataset, such as all 270 samples of runs that pass the verifier,
relax that function.

## From your own rollouts

`build_sft_samples_v1.py` reads raw Harbor trial directories and a `records.jsonl` with one row per
trial. The fields it uses: `campaign`, `training_allowed`, `split`, `interrupted`, `exception`,
`capture.complete`, `bench` (`deb`, `ade` or `spider2`), `native`, `joint_after`, `joint_strict`,
`trial_dir` (or `trial_rel` under `--results-root`), `trial_name`, `task_key`, `task_version`,
`attempt`. For lora-rs-v1 these came from the dbt-bench scorer, which is not public.

```bash
python3 -I sft/build_sft_samples_v1.py --records records.jsonl --results-root <results> \
  --label joint_after --out samples.jsonl                       # standard library only
python3 -I sft/build_sft_samples_v1.py --records records.jsonl --results-root <results> \
  --model <tokenizer dir> --render --verify --out samples-rendered.jsonl   # needs transformers
```

The rest of this page gives the rules the builder implements. They were set on 2026-11-17 from 256
trials and 8,428 main-thread requests of a measurement run on GH200, checked token by token with
the model's own tokenizer.

## 1. Rules in short

1. **One trial, one sample**; a trial whose context was compressed is split into 2–3 samples. Of 256
   trials, 234 had 1 segment, 21 had 2 and 1 had 3.
2. **Use only `agent/openai-requests/`**, the agent's own requests to the inference server. Not
   `agent/trajectory.json`, which is a derived ATIF-v1.7 file.
3. **Exclude four things**: subagent requests, context-compression summary calls, dead turns (the
   ones the client retried), and splicing across a compression.
4. **Keep truncated tool output**: it is what the model read.
5. **Render with the model's own `chat_template.jinja`**; never hand-write the vLLM tool-parser format.
6. **Keep the thinking**, and let the template decide which turns keep it.

## 2. Inputs

| What | Where (dbt-bench GPU kit layout) |
|---|---|
| a trial | `results/rollouts-train-v1/<worker>/batch-NN/members/<task_key>/jobs/<task_key>/<trial_name>/` |
| the trial index | `results/rollouts-train-v1/trials.jsonl` |
| scoring records (selection) | `scoring/out/rollouts-train-v1/records.jsonl` |

Nothing from `remeasure-next-v1` (a base-model measurement) may enter training.

Run the builder next to the trials and copy only `samples.jsonl`: about 0.28 MB per sample, 70–140
MB for a few hundred. A passing trial's `agent/openai-requests/` is 5.3 MB at the median (mean 7.3
MB, max 30 MB); all 784 trials' captures are 5–6 GB. Request files are cumulative (request n holds
turns 1..n-1), so a directory grows roughly with the square of its turns, but only each segment's
last request is needed.

## 3. Which trials

Every condition must hold:

| Condition | Note |
|---|---|
| `campaign == "rollouts-train-v1"` | |
| `training_allowed == true` | hard gate, set by the scorer from the registry of measured trials, Harbor trial ids and `result.json` hashes; do not recompute it |
| `split == "train"` | |
| `interrupted` false, `exception` empty | an interrupted trajectory is incomplete |
| `capture.complete == true` | |
| **label is 1** | data-eng-bench (DEB): `joint_after`; ADE and Spider2 have no audit (their `joint_*` are null): `native` |

A DEB trial with `joint_after` null is not a pass: the audit abstained (no evidence, or a disputed
expected value). Leave it out.

## 4. A trial directory

```
<trial_name>/
├── config.json           task and agent configuration
├── result.json           verifier_result.rewards.reward is the native score
├── trial.log
├── agent/
│   ├── openai-requests/  the request capture: one file = one request + its response
│   ├── qwen-sessions/    the client's own session log and the memory files it wrote
│   ├── trajectory.json   derived; do not use
│   └── qwen-code.txt
├── artifacts/            the submission
└── verifier/
```

`agent/openai-requests/openai-<ISO timestamp>-<id>[-subagent-<name>-<hash>].json`:

```
{ "timestamp",
  "request":  { "messages": [...], "tools": [...], "temperature", "top_p", "max_tokens",
                "chat_template_kwargs": {"enable_thinking": true} },
  "response": { "choices": [ { "message": { "content", "reasoning_content", "reasoning",
                                            "tool_calls" }, "finish_reason" } ],
                "usage": { "prompt_tokens", "completion_tokens", ... } },
  "error",
  "context":  { "sessionId", "promptId" } }
```

Every request carries the whole conversation so far, so a segment's last request holds its history
and that request's response holds the final turn. `response.usage` is the server's own token count,
used to check the rendering (section 7).

## 5. What is excluded

Of 8,428 main-thread requests, 8,393 were usable and 35 were excluded.

1. **Subagent requests.** The file name contains `-subagent-` (equivalently, `promptId` without the
   `sessionId` prefix has a name between two `#`; the main thread looks like `########0`; the two
   tests agree on all 9,427 files). The only subagent was `managed-auto-memory-extractor`: 999
   requests, in 241 of 256 trials. It is a different agent (its own system prompt, 5 tools against
   the main thread's 10) that extracts memories, not dbt work. The memory files it writes come back
   into the main thread as user messages (99 such messages appended inside segments); they are
   already in the captured `messages` and stay as they are.
2. **Context-compression summaries.** The last message contains `You are the component that
   summarizes a conversation when its context window is about to overflow`: 23 requests in 22
   trials. Tools are disabled and the response is `<analysis>` + `<state_snapshot>` XML, the
   summarizer's output, not an agent action.
3. **Dead turns** (SDK retries). The response's `content` is blank and it has no `tool_calls`: 12, in
   6 trials. Each is followed by a resend with an identical message list, and no trial ends on one.
   Their `reasoning_content` is very long (47k–220k characters, up to about 55k tokens, past
   `max_tokens` 32,768): the model spent its budget thinking. `finish_reason` does not show it: all
   9,427 requests say `stop`, none `length`. Drop the turn, not the trial; a dead turn never enters
   the history, so taking each segment's last usable request (section 6) skips it.
4. **Splicing across a compression**: see section 6.

**Not excluded: truncated tool output.** The client truncates large tool outputs and leaves
`Tool output truncated. Persisted tool-output artifact: /root/.qwen/tmp/.../tool-results/<id>.txt`
(20 messages in 17 trials). Keep it: it is what the model read. The artifact lives in the container,
not in the trial directory; filling it in would differ from inference.

## 6. Segments and samples

1. Drop subagent files and sort the rest by file name (ISO timestamp): the main-thread sequence.
2. Cut before a request whose `messages` do not continue the previous request's (the previous list
   is not a prefix of it). A shorter list is not enough as a test: after a compression the client
   rebuilds the history, so the next request starts with the `<state_snapshot>` as its first user
   message and the one after it brings back the original task prompt, which does not continue the
   previous request either. Splitting on length alone mixes both sides of a compression into one
   segment and lost about 8% of the segments.
3. In each segment take the last request that is neither a summary call nor a dead turn (a summary
   call is usually the segment's last request).
4. Sample = that request's `messages` + `tools` + its response's assistant message as the final turn.
5. Check: every earlier usable request's `messages` must be a prefix of the chosen one's. Step 2
   guarantees it; the script still checks and skips a segment that fails.

A segment after a compression looks like `[system, user (task), assistant, user (summary),
assistant, tool, ...]`, with the summary restored as a user message. These are valid samples. On a
fixture of 33 passing trials: 39 samples (3 trials gave 3 segments each), no segment lost.

## 7. Rendering

Three things must be right:

1. **Join a message's content parts with `"\n"`.** In the capture, `tool` content is always a list of
   parts (all 261,317 of them), so is `user`; `assistant` and `system` are strings. vLLM's OpenAI
   server joins text parts with `"\n"` before templating; the template itself concatenates them
   with nothing between. Join first, or every multi-part message loses tokens.
2. **Parse `tool_calls[].function.arguments` from its JSON string into a dict**: the template
   iterates `arguments|items`.
3. **Pass `tools` to the template**: it puts the tool definitions at the start of the system block.

The server runs `--tool-call-parser qwen3_coder --reasoning-parser qwen3`, which turns the model's
XML tool calls and `<think>` into OpenAI `tool_calls` and `reasoning_content`. Training goes the
other way, and the model's `chat_template.jinja` does exactly that: it renders `tool_calls` as

```
<tool_call>
<function=NAME>
<parameter=PARAM>
value
</parameter>
</function>
</tool_call>
```

the characters the model actually generates. So render with
`tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)`,
with the tokenizer of `Qwen/Qwen3.6-35B-A3B` at revision `995ad96eacd98c81ed38be0c5b274b04031597b0`.

**The target.** The generation prompt ends with `<|im_start|>assistant\n<think>\n`, so the opening
`<think>` belongs to the prompt, not to the loss:

```
reasoning_content.strip() + "\n</think>\n\n" + content.strip() + tool-call XML + "<|im_end|>"
```

Tool-call XML: before the first call `\n\n` if `content` is not blank, nothing if it is; `\n` before
each later call. String parameter values verbatim, others `json.dumps(v, ensure_ascii=False)`.

**Checked against the server** on 33 passing trials, 1,135 turns:

| | Result |
|---|---|
| rendered prompt vs `usage.prompt_tokens` | 1,135/1,135 identical |
| rebuilt target vs `usage.completion_tokens` | 1,130/1,135 identical |

The 5 others are 1 token short: the model emitted a newline after `</tool_call>` that the tool parser
normalized away, which the capture cannot restore (their `content` is whitespace only). 0.44%, 1
token each. `--verify` reports this count.

## 8. Thinking

Train on it, and let the template decide. It renders a turn's `<think>` block when
`preserve_thinking` is true or `loop.index0 > ns.last_query_index`, the index of the last real user
message (`tool` messages do not count, so tool loops do not move it).

- Most segments have one real user message (index 1) followed only by assistant and tool messages,
  so every turn keeps its thinking: a 41-turn sample has `<think>` in all 41 assistant spans.
- When user messages are appended later (the memory injection), `last_query_index` moves and the
  template drops the thinking of the turns before it: 28 of 279 segments.

Both are the template's own rules, the same template vLLM uses at inference, so rendering the whole
segment once matches deployment; that is the default. `--preserve-thinking` keeps every turn's
thinking instead (what the model saw when it generated each turn); it changes only those 28 segments.

Assistant messages carry `reasoning_content` and `reasoning` with the same value; use
`reasoning_content`. The template trims both `content` and `reasoning_content`.

## 9. Loss mask

Render the whole segment once and put the loss only on the assistant spans. The template merges
consecutive `tool` messages into one `<|im_start|>user` block (several `<tool_response>`), so locate
the spans in the rendered text, not message by message:

- a span starts after `<|im_start|>assistant\n`, and after a `<think>\n` that follows it;
- it ends after `<|im_end|>`, which is included so that the model learns to stop.

Tokenize once with `return_offsets_mapping=True` and map the character spans to token spans
(`convert.py`). The last span's text equals `target_text + "<|im_end|>"`, and there is one span per
assistant turn.

## 10. Self-checks

| Check | Expected |
|---|---|
| `--verify` `prompt_off` | 0; otherwise content parts were not joined with `\n` or `arguments` is not a dict |
| `--verify` `target_off` | ≲0.5% of turns, 1 token each |
| `request_kinds` has `subagent` | yes, only `managed-auto-memory-extractor`; any other subagent needs a look first |
| number of `assistant_spans` | equals the number of assistant turns (the builder sets `null` otherwise) |
| end of each span | `<|im_end|>` |
| `<state_snapshot>` or `You are the component that summarizes` in a target | never (a summary call slipped through) |
| samples vs trials | a few more samples than trials (compressed trials give 2–3) |

## Pitfalls

- **Run the `--verify` gate with the venv that tokenizes for training.** The check in section 7 used
  transformers 4.57.6, the version vLLM served with; with 5.x, `apply_chat_template` is not
  guaranteed to render the same. For lora-rs-v1 it did: 5.23 and 4.57.6 gave the same text md5,
  spans and token ids on synthetic samples, and `--verify` under 5.23 on 3 real trials gave 90/90 for
  both prompt and target. If `prompt_off` is not 0, the transformers version differs from the
  server's, not the data: render with 4.57.6, store the text (`--render`) and train on it
  (`convert.py --use-rendered`), or find the difference first. A few `target_off` (≲0.5%, 1 token
  each) are the parser-normalized newline and do not depend on the version.
- **CUDA.** Do not put a newer CUDA's `lib64` on `LD_LIBRARY_PATH` (lora-rs-v1 had a CUDA 12.9
  toolkit for FlashInfer's JIT, which needs `cublasLt.h`): it shadows the cuBLAS that torch cu128
  ships and every GEMM fails with `CUBLAS_STATUS_INVALID_VALUE`. `$CUDA_HOME/bin` on `PATH` is enough.
- **fla backward on Hopper.** flash-linear-attention 0.6 on sm_90 with Triton 3.6 refuses the
  backward pass and needs tilelang installed; GB200 (sm_100) does not, and its numbers were checked
  (`train/test_fla.py`).
- **Trial path resolution.** When a record's `trial_dir` is empty or missing here, the builder falls
  back to `--results-root` + `trial_rel`; `resolved_via:trial_dir` / `resolved_via:results_root`
  in its report says which. (An earlier version turned an empty `trial_dir` into `Path('.')`, an
  existing directory, silently ignored `--results-root` and produced no samples.)

## Don'ts

- Do not train on `remeasure-next-v1` or on any test-split trajectory.
- Do not recompute `training_allowed`.
- Do not treat `joint_after` null as 0.
- Do not fill in truncated tool output.
- Do not change sampling to "align" anything: the rollouts used temperature 0.6, top_p 0.95, top_k 20,
  `max_tokens` 32,768 and `enable_thinking: true`.
- Do not push raw trajectories to a public place.
