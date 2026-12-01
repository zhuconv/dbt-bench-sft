#!/usr/bin/env python
"""peft saved the adapter against the TEXT-ONLY class (Qwen3_5MoeForCausalLM), so its keys are
    base_model.model.model.layers.N.<sub>.lora_{A,B}.weight
vLLM serves this checkpoint with Qwen3_5MoeForConditionalGeneration, whose module tree is
    language_model.model.layers.N.<sub>
With the original keys vLLM matches NOTHING and applies the adapter silently as a no-op
(observed: base and LoRA log-probs bit-identical). Rewrite the keys to
    base_model.model.language_model.model.layers.N.<sub>.lora_{A,B}.weight
Writes a COPY; the training checkpoint is never touched.
"""
import json, os, shutil, sys
from safetensors.torch import load_file, save_file

src, dst = sys.argv[1], sys.argv[2]
OLD, NEW = "base_model.model.model.layers.", "base_model.model.language_model.model.layers."
sd = load_file(os.path.join(src, "adapter_model.safetensors"))
out, n = {}, 0
for k, v in sd.items():
    if not k.startswith(OLD):
        sys.exit(f"ABORT: unexpected key {k}")
    out[NEW + k[len(OLD):]] = v
    n += 1
assert len(out) == len(sd) == n, "key collision during rename"
os.makedirs(dst, exist_ok=True)
save_file(out, os.path.join(dst, "adapter_model.safetensors"), metadata={"format": "pt"})
shutil.copyfile(os.path.join(src, "adapter_config.json"), os.path.join(dst, "adapter_config.json"))
print(f"renamed {n} tensors -> {dst}")
print("sample:", next(iter(out)))
