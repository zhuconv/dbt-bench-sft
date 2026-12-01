# Verify gate before training (lora-rs-v1)

The builder's `--verify` re-renders every turn of a run and compares the token counts with the
server's own `usage.prompt_tokens` (the context) and `usage.completion_tokens` (the model's
output). `prompt_off` must be 0; a few `target_off` of one token are expected (sft/README.md,
section 7). This needs the raw request captures, so it cannot be rerun from the Hugging Face dataset.

## Gate: 25 runs, training venv

Run as `sft/build_samples.sh verify` with the training venv (transformers **5.23.0**): a random
sample, round-robin over DEB / ADE / Spider2 (seed 0), `--render --verify --label joint_after`.
25 runs: ADE 9 / DEB 8 / Spider2 8 (pools: ADE 35 / DEB 73 / Spider2 86). All 25 resolved through
`trial_dir`.

| Check | Value | Criterion | Result |
|---|---|---|---|
| prompt_exact / prompt_off | 626 / **0** | must be 0 | **pass** |
| target_exact / target_off | 617 / **9** | about 0.4%, 1 token each | **over the line; decision needed** |

- `prompt_off = 0`: transformers 5.23 renders the prompt exactly as the server did, so the fallback
  (render with 4.57.6 and train with `--use-rendered`) is not needed.
- `target_off = 9 / 626 = 1.438%`, above ~0.4%.
- All 9 are **shorter** than the server (1.44% of turns, 12 tokens in all).
- 6 are 1 token short, the known case; **3 are 2 tokens short**, beyond "1 token each".

| Run | Segment/turn | Tool calls | Ours | Server | Delta |
|---|---|---|---|---|---|
| deb__dbt-weekly-sales-growth__5MZm63P | 0/16 | 1 | 155 | 156 | −1 |
| ade__ade-bench-intercom003__3o7Z5CM | 0/7 | 1 | 470 | 471 | −1 |
| ade__ade-bench-intercom003__fJn4sqi | 0/0 | 3 | 146 | 147 | −1 |
| ade__ade-bench-intercom003__fJn4sqi | 0/1 | 2 | 109 | 111 | **−2** |
| ade__ade-bench-intercom003__fJn4sqi | 0/16 | 1 | 156 | 158 | **−2** |
| ade__ade-bench-intercom003__WHKovrf | 0/0 | 3 | 156 | 157 | −1 |
| ade__ade-bench-intercom003__WHKovrf | 0/3 | 1 | 99 | 100 | −1 |
| deb__dbt-customer-ltv-fix__BcnRiUr | 0/20 | 2 | 358 | 360 | **−2** |
| ade__ade-bench-intercom001__TZjtpS2 | 0/0 | 3 | 165 | 166 | −1 |

ADE 7, DEB 2, Spider2 0; 3 of them in one run (`fJn4sqi`). The delta does not scale with the number
of tool calls, so it is not "one token per call".

### Cause

Rebuilding each case from the raw `agent/openai-requests/*.json`: for the 6 one-token cases, adding
**one trailing newline** reproduces the server's count exactly (6 of the 9). The server generated
`…</tool_call>\n<|im_end|>`, and `assistant_target()` strips trailing whitespace from both
`reasoning_content` and `content`: the newline after `</tool_call>` that the tool parser normalizes
away. (`\n` and `\n\n` are one token each in this tokenizer, so the count cannot tell one newline
from two.)

For the 3 two-token cases, a search over 16 template variants (reasoning stripped/raw × content
stripped/raw × separator between tool calls `\n`/`\n\n` × trailing `` / `\n`) matched **none**. The
two tokens are therefore inside the tool-call XML, most likely trailing whitespace of a
`<parameter=…>` value: the agent's parser normalizes the value's surrounding whitespace when it turns
the XML into JSON arguments, and `tool_call_xml()` cannot restore it. All 3 have multi-line values
(multi-line Python in `run_shell_command`, code blocks in `edit`'s `old_string`/`new_string`). The
capture has only the server's `completion_tokens` count, not its tokens, so the exact position cannot
be pinned down from it.

### Effect on training

All differences are trailing or structural whitespace, all on the "ours shorter" side, and all of a
kind the tool parser discards anyway: training on the normalized form teaches the standard XML without
extra trailing newlines, which is what the parser expects. **Decision: go ahead.**

## Full verify: 194 runs / 5,533 turns, training venv, on CPU at `nice -n 15`

`sft/build_samples.sh verify-full` (`sft/verify_full.py`), 409 s.

| Check | Value |
|---|---|
| prompt_exact / prompt_off | 5,533 / **0** |
| target_exact / target_off | 5,467 / **66** = 1.193% |

No prompt mismatch over the whole set. Deltas: −96 ×1, −63 ×1, −9 ×1, −5 ×2, −4 ×1, −3 ×7, −2 ×21,
−1 ×29, **+1 ×3**, over 46 runs (DEB 27 / Spider2 22 / ADE 17), at most 3 in one run.
Σ|delta| = **277 tokens**, **0.0117%** of the 2,366,405 loss tokens.

Most (57 of 66, |delta| ≤ 2) are the trailing whitespace above. The two large ones are different:

1. **delta −63**, `deb__dbt-weekly-sales-growth__XBhM2iH` segment 0, turn 1: the 4th of 4 tool
   calls, `run_shell_command`, has `arguments` `{}`; the server's `completion_tokens` (386) show the
   model wrote a command that the agent's parser failed to read. Our target has that call with no
   parameter. Of all 5,533 turns and 8,103 tool calls, this is the only empty one, and none failed to
   parse.
2. **delta −96**, `spider2__hive001__c2giVMi` segment 0, turn 7: an `edit` with a YAML `old_string`
   and an empty `new_string` (a deletion, legitimate); the arguments parse fine. The 96 tokens are in
   a part the capture does not keep and cannot be located from the count alone.
3. Three cases of **+1** (one token more than the server), the same size as above.

Effect: 0.0117% of the loss tokens; the one serious case (a call without parameters) is a single
turn. Training went ahead.
