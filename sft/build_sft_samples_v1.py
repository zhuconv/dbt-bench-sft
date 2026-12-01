#!/usr/bin/env python3
"""Turn dbt-bench rollout trials into multi-turn SFT samples.

    build_sft_samples_v1.py --records <scoring out>/records.jsonl --results-root <dir>
        --out samples.jsonl [--model <hf snapshot>] [--verify] [--label joint_after]

Reads the scorer's records.jsonl, keeps the trials that may be trained on, rebuilds each
one from the agent's own OpenAI request capture, and writes one JSON object per sample.

Only the native capture in <trial>/agent/openai-requests/ is used. Each file there is one
request plus its response, and each request carries the whole conversation so far, so the
last request of a segment holds the conversation and its response holds the final turn.

What is dropped, and why:
  * subagent requests ('-subagent-' in the filename): a separate agent with its own system
    prompt and tools, not the dbt agent's own behaviour;
  * context-compression summaries (the last message is the summarizer prompt): the response
    is a <state_snapshot>, not an agent action;
  * dead turns (response has neither content nor tool calls): the client resent the identical
    request, so the retry is the real turn. finish_reason is 'stop' on these, not 'length'.
Tool output that the client truncated is kept verbatim: it is what the model actually read.

Rendering (verified token-exactly against the serving side's own prompt_tokens and
completion_tokens on the GH200 measurement capture):
  * every message's content list is joined into one string with '\n', the way vLLM's OpenAI
    server does before it applies the template;
  * tool_calls[].function.arguments is parsed from its JSON string into a dict, because the
    chat template iterates it with |items;
  * prompt = apply_chat_template(messages, tools=..., add_generation_prompt=True);
  * target = reasoning_content + '\n</think>\n\n' + content + <tool_call> XML + '<|im_end|>'.
The template renders tool calls in the qwen3_coder XML form the model emits, so never
hand-write the vLLM tool-parser shape.
"""
import argparse, json, sys, collections
from pathlib import Path

SUMMARIZER = 'You are the component that summarizes a conversation when its context window is about to overflow'
IM_END = '<|im_end|>'


def flatten(content):
    """vLLM's OpenAI server joins content parts with a newline before templating."""
    if isinstance(content, list):
        return '\n'.join(p.get('text', '') for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else ''


def prep_messages(msgs):
    out = []
    for m in msgs:
        m = json.loads(json.dumps(m))
        m['content'] = flatten(m.get('content'))
        for tc in (m.get('tool_calls') or []):
            fn = tc.get('function') or {}
            if isinstance(fn.get('arguments'), str):
                try:
                    fn['arguments'] = json.loads(fn['arguments'])
                except Exception:
                    fn['arguments'] = {}
        out.append(m)
    return out


def tool_call_xml(tool_calls, content):
    """The same bytes the chat template emits for an assistant turn's tool calls."""
    parts = []
    for i, tc in enumerate(tool_calls or []):
        fn = tc.get('function') or tc
        args = fn.get('arguments')
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        head = ('\n\n' if content.strip() else '') if i == 0 else '\n'
        s = head + '<tool_call>\n<function=' + fn['name'] + '>\n'
        for k, v in (args or {}).items():
            v = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            s += '<parameter=' + k + '>\n' + v + '\n</parameter>\n'
        parts.append(s + '</function>\n</tool_call>')
    return ''.join(parts)


HEADER = '<|im_start|>assistant\n'
THINK_OPEN = '<think>\n'


def assistant_spans(text):
    """Character spans to train on: one per assistant turn, as the model generated it.

    The generation prompt ends with '<|im_start|>assistant\n<think>\n', so the opening
    <think> tag belongs to the prompt, not to the completion; '<|im_end|>' does belong to it.
    """
    spans, pos = [], 0
    while True:
        i = text.find(HEADER, pos)
        if i < 0:
            return spans
        start = i + len(HEADER)
        if text.startswith(THINK_OPEN, start):
            start += len(THINK_OPEN)
        end = text.find(IM_END, start)
        if end < 0:
            return None
        spans.append([start, end + len(IM_END)])
        pos = end + len(IM_END)


def assistant_target(message):
    rc = (message.get('reasoning_content') or '').strip()
    content = (message.get('content') or '').strip()
    return rc + '\n</think>\n\n' + content + tool_call_xml(message.get('tool_calls'), content)


def classify(path, request, response):
    """'subagent' | 'summarizer' | 'dead' | 'turn'."""
    if '-subagent-' in Path(path).name:
        return 'subagent'
    msgs = request.get('messages') or []
    if msgs and SUMMARIZER in flatten(msgs[-1].get('content')):
        return 'summarizer'
    m = ((response or {}).get('choices') or [{}])[0].get('message') or {}
    if not (m.get('content') or '').strip() and not (m.get('tool_calls') or []):
        return 'dead'
    return 'turn'


def load_requests(trial_dir):
    rows = []
    d = Path(trial_dir) / 'agent' / 'openai-requests'
    for f in sorted(d.glob('*.json')):
        try:
            x = json.load(open(f))
        except Exception as e:
            rows.append({'file': f, 'broken': str(e)})
            continue
        rows.append({'file': f, 'request': x.get('request') or {}, 'response': x.get('response') or {},
                     'kind': classify(f, x.get('request') or {}, x.get('response')),
                     'usage': (x.get('response') or {}).get('usage') or {}})
    return rows


def segments(rows):
    """Split the main thread wherever a request is not a continuation of the one before it.

    The client compresses the context when it is about to overflow and then rebuilds the
    history, so the message list both shrinks and changes: after a compression the first user
    message can be the <state_snapshot>, and the request after that can carry the original task
    prompt again. Testing only the length would leave requests from both sides of a compression
    in one segment, so compare the lists themselves.
    """
    main = [r for r in rows if not r.get('broken') and r['kind'] != 'subagent']
    segs, cur, prev = [], [], None
    for r in main:
        msgs = r['request'].get('messages') or []
        if prev is not None and not (len(msgs) >= len(prev)
                                     and json.dumps(msgs[:len(prev)]) == json.dumps(prev)):
            segs.append(cur); cur = []
        cur.append(r); prev = msgs
    if cur:
        segs.append(cur)
    return segs


def pick_label(rec, label_field):
    bench = rec.get('bench')
    if bench == 'deb':
        return rec.get(label_field)
    return rec.get('native')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', required=True, help="the scorer's records.jsonl")
    ap.add_argument('--results-root', help='prefix for trial_rel when trial_dir does not exist here')
    ap.add_argument('--out', required=True)
    ap.add_argument('--label', default='joint_after', choices=['joint_after', 'joint_strict'])
    ap.add_argument('--model', help='HF snapshot dir; needed for --verify and --render')
    ap.add_argument('--render', action='store_true', help='also store the rendered text and assistant spans')
    ap.add_argument('--preserve-thinking', action='store_true',
                    help='keep every turn\'s <think> when rendering (default: what vLLM does at serving time)')
    ap.add_argument('--verify', action='store_true',
                    help='check each turn against the serving side\'s prompt_tokens/completion_tokens')
    ap.add_argument('--campaign', default='rollouts-train-v1')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()

    tok = None
    if a.render or a.verify:
        if not a.model:
            sys.exit('--render/--verify need --model')
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)

    st = collections.Counter()
    kinds = collections.Counter()
    ver = collections.Counter()
    out = open(a.out, 'w')
    n_written = 0

    for line in open(a.records):
        rec = json.loads(line)
        st['records'] += 1
        if rec.get('campaign') != a.campaign:
            st['skip:other_campaign'] += 1; continue
        if not rec.get('training_allowed'):
            st['skip:training_not_allowed'] += 1; continue
        if rec.get('split') != 'train':
            st['skip:not_train_split'] += 1; continue
        if rec.get('interrupted') or rec.get('exception') not in (None, 'None'):
            st['skip:interrupted_or_exception'] += 1; continue
        cap = rec.get('capture') or {}
        if not cap.get('complete'):
            st['skip:capture_incomplete'] += 1; continue
        label = pick_label(rec, a.label)
        if label != 1:
            st['skip:label_%s' % ('null' if label is None else label)] += 1; continue

        # Try the recorded absolute path first, then --results-root/trial_rel. An empty trial_dir
        # must not become Path('') == Path('.'), which is a directory and would hide --results-root.
        candidates = []
        recorded = (rec.get('trial_dir') or '').strip()
        if recorded:
            candidates.append(('trial_dir', Path(recorded)))
        if a.results_root and (rec.get('trial_rel') or '').strip():
            candidates.append(('results_root', Path(a.results_root) / rec['trial_rel']))
        trial = None
        for source, cand in candidates:
            if (cand / 'agent' / 'openai-requests').is_dir():
                trial, used = cand, source
                break
        if trial is None:
            st['skip:no_capture_dir'] += 1
            st['skip:no_capture_dir:no_candidate_path' if not candidates else
               'skip:no_capture_dir:paths_missing'] += 1
            continue
        st['resolved_via:' + used] += 1

        rows = load_requests(trial)
        for r in rows:
            kinds[r.get('kind', 'broken')] += 1
        segs = segments(rows)
        kept = 0
        for si, seg in enumerate(segs):
            usable = [r for r in seg if r['kind'] == 'turn']
            if not usable:
                st['segment:no_usable_turn'] += 1; continue
            last = usable[-1]
            msgs = prep_messages(last['request'].get('messages') or [])
            final = ((last['response'].get('choices') or [{}])[0].get('message') or {})
            tools = last['request'].get('tools')
            # every earlier usable request must be a prefix of the one we keep
            prefix_ok = True
            for r in usable[:-1]:
                p = prep_messages(r['request'].get('messages') or [])
                if json.dumps(msgs[:len(p)]) != json.dumps(p):
                    prefix_ok = False; break
            if not prefix_ok:
                st['segment:prefix_broken'] += 1; continue

            sample = {
                'campaign': rec.get('campaign'), 'task_key': rec.get('task_key'),
                'task_version': rec.get('task_version'), 'bench': rec.get('bench'),
                'attempt': rec.get('attempt'), 'trial_name': rec.get('trial_name'),
                'segment': si, 'n_segments': len(segs), 'label_field': a.label, 'label': label,
                'native': rec.get('native'), 'joint_after': rec.get('joint_after'),
                'joint_strict': rec.get('joint_strict'),
                'turns_in_segment': len(usable),
                'dropped': {k: sum(1 for r in seg if r['kind'] == k) for k in ('summarizer', 'dead')},
                'messages': msgs,
                'tools': tools,
                'final_assistant': {'content': final.get('content'),
                                    'reasoning_content': final.get('reasoning_content'),
                                    'tool_calls': final.get('tool_calls')},
                'target_text': assistant_target(final),
            }

            if a.verify:
                for r in usable:
                    m = prep_messages(r['request'].get('messages') or [])
                    t = tok.apply_chat_template(m, tools=r['request'].get('tools'),
                                                add_generation_prompt=True, tokenize=False)
                    n = len(tok(t, add_special_tokens=False)['input_ids'])
                    pt = r['usage'].get('prompt_tokens')
                    ver['prompt_exact' if n == pt else 'prompt_off'] += 1
                    fm = ((r['response'].get('choices') or [{}])[0].get('message') or {})
                    k = len(tok(assistant_target(fm) + IM_END, add_special_tokens=False)['input_ids'])
                    ct = r['usage'].get('completion_tokens')
                    ver['target_exact' if k == ct else 'target_off'] += 1

            if a.render:
                full = msgs + [{'role': 'assistant', 'content': final.get('content'),
                                'reasoning_content': final.get('reasoning_content'),
                                'tool_calls': prep_messages([{'role': 'assistant',
                                                              'tool_calls': final.get('tool_calls') or []}])[0]['tool_calls']}]
                kw = {'preserve_thinking': True} if a.preserve_thinking else {}
                text = tok.apply_chat_template(full, tools=tools, add_generation_prompt=False,
                                               tokenize=False, **kw)
                spans = assistant_spans(text)
                if spans is not None and len(spans) != sum(1 for m in full if m['role'] == 'assistant'):
                    spans = None
                sample['text'] = text
                sample['assistant_spans'] = spans
                if spans is None:
                    st['render:spans_failed'] += 1
            out.write(json.dumps(sample, ensure_ascii=False) + '\n')
            kept += 1; n_written += 1
        st['trials_used' if kept else 'trials_no_sample'] += 1
        if a.limit and st['trials_used'] >= a.limit:
            break
    out.close()
    report = {'selection': dict(st), 'request_kinds': dict(kinds), 'samples_written': n_written}
    if a.verify:
        report['verification'] = dict(ver)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
