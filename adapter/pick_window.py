#!/usr/bin/env python
"""Pick ONE fixed token window and write it to json, so the local reference and the vLLM
side provably score the same tokens. Tail window of the first DEB sample long enough --
the HEAD of these samples is byte-identical across trials (shared system prompt + tool
definitions), which silently made an earlier comparison test only one distinct input."""
import json, sys
data, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4096
for line in open(data):
    r = json.loads(line)
    if r["n_tokens"] >= n and r["meta"]["bench"] == "deb":
        ids = r["input_ids"][-n:]
        json.dump({"id": r["id"], "bench": r["meta"]["bench"], "n": len(ids), "input_ids": ids},
                  open(out, "w"))
        print(f"window: {r['id']} tail {len(ids)} tokens -> {out}")
        break
else:
    sys.exit("no sample long enough")
