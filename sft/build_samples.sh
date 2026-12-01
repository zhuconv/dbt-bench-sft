#!/bin/bash
# Raw Harbor trials -> $WORK/samples.jsonl -> $WORK/train.jsonl (tokenized rows for train.py).
# This is how the lora-rs-v1 training data was built. Without the raw trials, start from the
# Hugging Face dataset instead: sft/fetch_samples.py, then sft/convert.py (README.md, step 1).
#
# usage: build_samples.sh [stage ...]   stages: preflight verify gen convert   (default: all)
#                                       verify-full: every selected trial, for a background run
#   RECORDS=<path>        records.jsonl written by the scorer (required)
#   RESULTS_ROOT=<dir>    prefix for a record's trial_rel when its trial_dir does not exist here (required)
#   MODEL_SNAPSHOT=<dir>  local dir with the base model's tokenizer files + chat_template.jinja
#                         (verify, verify-full, convert)
#   WORK=<dir>            output directory (default: ./work)
#   PY=<python>           python of the training venv (default: python)
#   VERIFY_PY=<python>    python for the verify gate (default: $PY)
#   VERIFY_LIMIT=25       how many trials the --verify pass walks (it is the slow stage)
#   VERIFY_SEED=0
#
# verify checks our token counts against the server's own usage numbers. The gate must run under
# the venv that actually tokenizes during training (sft/README.md, "Pitfalls"):
# apply_chat_template is not guaranteed identical between transformers 4.57.6 (the serving side)
# and 5.23 (training); for lora-rs-v1 they matched.
# gen runs under plain python3 -I (stdlib only, per sft/README.md).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RECORDS=${RECORDS:?set RECORDS to the records.jsonl written by the scorer}
RESULTS=${RESULTS_ROOT:?set RESULTS_ROOT to the directory that trial_rel paths are relative to}
WORK=${WORK:-$PWD/work}
PY=${PY:-python}
SPEC=${SPEC_SCRIPT:-$HERE/build_sft_samples_v1.py}
VERIFY_PY=${VERIFY_PY:-$PY}
VERIFY_LIMIT=${VERIFY_LIMIT:-25}
VERIFY_SEED=${VERIFY_SEED:-0}
mkdir -p $WORK $WORK/logs
STAGES="${@:-preflight verify gen convert}"

for s in $STAGES; do
echo "================ stage $s  $(date +%H:%M:%S)"
case $s in

preflight)
  ls -la $RECORDS || exit 1
  # the scorer writes run-log.json AFTER records.jsonl; without it, records.jsonl may be
  # half-written.
  if [ ! -f "$(dirname $RECORDS)/run-log.json" ]; then
    echo "REFUSING: $(dirname $RECORDS)/run-log.json missing -- scoring is not finished"; exit 1
  fi
  python3 -I - "$RECORDS" "$RESULTS" <<'PY'
import json, sys, os, collections
recs = [json.loads(l) for l in open(sys.argv[1])]
results_root = sys.argv[2]
st = collections.Counter(); sel = []
for r in recs:
    st['records'] += 1
    if r.get('campaign') != 'rollouts-train-v1': st['other_campaign'] += 1; continue
    if not r.get('training_allowed'): st['not_training_allowed'] += 1; continue
    if r.get('split') != 'train': st['not_train_split'] += 1; continue
    if r.get('interrupted') or r.get('exception') not in (None, 'None'): st['interrupted'] += 1; continue
    if not (r.get('capture') or {}).get('complete'): st['capture_incomplete'] += 1; continue
    bench = r.get('bench')
    label = r.get('joint_after') if bench == 'deb' else r.get('native')
    if label != 1:
        st['label_null' if label is None else f'label_{label}'] += 1; continue
    sel.append(r); st[f'SELECTED_{bench}'] += 1
print('selection:', json.dumps(dict(st), indent=1))
print('selected trials:', len(sel))
# the spec script resolves trial_dir, falling back to results_root/trial_rel.
# NOTE Path('') -> '.' which IS a dir, so a record with no trial_dir silently ignores
# --results-root and gets skipped as no_capture_dir. Check that here instead.
bad = []
for r in sel:
    td = r.get('trial_dir') or ''
    p = td if td and os.path.isdir(td) else (os.path.join(results_root, r['trial_rel'])
                                             if r.get('trial_rel') else '')
    if not p or not os.path.isdir(os.path.join(p, 'agent', 'openai-requests')):
        bad.append((r.get('trial_name'), td, r.get('trial_rel')))
print('selected trials whose capture dir cannot be resolved:', len(bad))
for b in bad[:10]: print('  ', b)
print('has trial_dir field:', sum(1 for r in sel if r.get('trial_dir')),
      '| has trial_rel field:', sum(1 for r in sel if r.get('trial_rel')))
PY
  ;;

verify)
  # pre-flight gate: a RANDOM, bench-stratified subset of VERIFY_LIMIT trials (not the first N,
  # which --limit would give). Round-robin over DEB / ADE / Spider so all three are covered.
  python3 -I - "$RECORDS" "$WORK/records-verify-subset.jsonl" "$VERIFY_LIMIT" "$VERIFY_SEED" <<'PY'
import json, sys, random, collections
recs = [json.loads(l) for l in open(sys.argv[1])]
out_path, n_want, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
def ok(r):
    if r.get('campaign') != 'rollouts-train-v1': return False
    if not r.get('training_allowed') or r.get('split') != 'train': return False
    if r.get('interrupted') or r.get('exception') not in (None, 'None'): return False
    if not (r.get('capture') or {}).get('complete'): return False
    label = r.get('joint_after') if r.get('bench') == 'deb' else r.get('native')
    return label == 1
sel = [r for r in recs if ok(r)]
by = collections.defaultdict(list)
for r in sel:
    by[r.get('bench')].append(r)
rng = random.Random(seed)
for v in by.values():
    rng.shuffle(v)
picked, keys = [], sorted(by)
while len(picked) < n_want and any(by[k] for k in keys):
    for k in keys:
        if by[k] and len(picked) < n_want:
            picked.append(by[k].pop())
with open(out_path, 'w') as f:
    for r in picked:
        f.write(json.dumps(r) + '\n')
print('verify subset:', len(picked), 'trials | per bench:',
      dict(collections.Counter(r.get('bench') for r in picked)),
      '| pool per bench:', {k: len(v) + sum(1 for p in picked if p.get('bench') == k) for k, v in by.items()})
PY
  echo "verify with the TRAINING venv ($VERIFY_PY) on the stratified subset"
  $VERIFY_PY -I $SPEC --records $WORK/records-verify-subset.jsonl --results-root $RESULTS \
    --model ${MODEL_SNAPSHOT:?set MODEL_SNAPSHOT} --render --verify --label joint_after \
    --out $WORK/samples-verify.jsonl 2>&1 | tee $WORK/logs/verify.json
  python3 -I - "$WORK/logs/verify.json" <<'PY'
import json, sys, re
txt = open(sys.argv[1]).read()
rep = json.loads(txt[txt.index('{'):])
v = rep.get('verification', {})
print('VERIFICATION', json.dumps(v))
bad = v.get('prompt_off', 0) + v.get('target_off', 0)
print('GATE', 'PASS -- prompt_off=0 and target_off=0' if bad == 0 else
      f'ATTENTION: {bad} mismatching turns (prompt_off={v.get("prompt_off",0)} '
      f'target_off={v.get("target_off",0)}) -- stop and report')
PY
  ;;

verify-full)
  # the whole selected set, niced, meant to run in the background while training.
  # verify_full.py reuses the spec module's functions but records WHICH trial/turn differs.
  nice -n 15 $VERIFY_PY -I $HERE/verify_full.py --records $RECORDS --results-root $RESULTS \
    --model ${MODEL_SNAPSHOT:?set MODEL_SNAPSHOT} --out $WORK/logs/verify-full.json 2>&1 \
    | tee $WORK/logs/verify-full.log
  ;;

gen)
  python3 -I $SPEC --records $RECORDS --results-root $RESULTS \
    --label joint_after --out $WORK/samples.jsonl 2>&1 | tee $WORK/logs/gen.json
  wc -l $WORK/samples.jsonl
  ;;

convert)
  $PY $HERE/convert.py $WORK/samples.jsonl -o $WORK/train.jsonl \
    --model ${MODEL_SNAPSHOT:?set MODEL_SNAPSHOT} \
    --dump-text $WORK/dump-first.txt 2>&1 | tee $WORK/logs/convert.json
  $PY - "$WORK/train.jsonl" <<'PY'
import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
L=sorted(r['n_tokens'] for r in rows)
print(f"rows={len(rows)} total_tokens={sum(L)} loss_tokens={sum(r['n_loss_tokens'] for r in rows)}")
print(f"len p50={L[len(L)//2]} p90={L[int(.9*len(L))]} max={L[-1]} over_64k={sum(x>65536 for x in L)} "
      f"over_100k={sum(x>100000 for x in L)} over_131k={sum(x>131072 for x in L)}")
import collections
print("by bench:", collections.Counter(r['meta']['bench'] for r in rows))
PY
  ;;
esac
done
echo "BUILD_SAMPLES_DONE $(date +%H:%M:%S)"
