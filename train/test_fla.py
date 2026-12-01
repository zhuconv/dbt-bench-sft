"""fla chunk_gated_delta_rule fwd+bwd check on GB200 / aarch64 / sm_100.

Same check as the earlier H100 one but over several sequence lengths, because the
kernel autotunes per shape and the H100 run flagged fla#640 (fla 0.6 + Triton 3.4-3.7 on
*Hopper* computes gated chunk_bwd_dqkwg wrong). On sm_100 that gate (IS_NVIDIA_HOPPER,
cap major == 9) does not fire -- and it raises rather than silently miscomputing -- so this
run both confirms the path and checks the numbers at training-sized T.

Reference: transformers' torch_chunk_gated_delta_rule on the same GPU.
NOTE: needs torch's own cublas -- do not put CUDA 12.9's lib64 on LD_LIBRARY_PATH.

    python train/test_fla.py 256 4096 16384      # sequence lengths (default: these three)
"""
import sys, time, torch

torch.manual_seed(0)
B, HV, K, V = 1, 32, 128, 128


def mk(T):
    return (torch.randn(B, T, HV, K, device="cuda", dtype=torch.bfloat16),
            torch.randn(B, T, HV, K, device="cuda", dtype=torch.bfloat16),
            torch.randn(B, T, HV, V, device="cuda", dtype=torch.bfloat16),
            -torch.rand(B, T, HV, device="cuda", dtype=torch.float32) * 0.1,
            torch.rand(B, T, HV, device="cuda", dtype=torch.bfloat16),
            torch.randn(B, T, HV, V, device="cuda", dtype=torch.bfloat16))


def run(fn, args):
    q, k, v, g, b, do = [x.detach().clone().requires_grad_(True) for x in args]
    o, _ = fn(q, k, v, g=g, beta=b, use_qk_l2norm_in_kernel=True)
    o.backward(do)
    return o.detach().float(), [x.grad.float() for x in (q, k, v, g, b)]


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import torch_chunk_gated_delta_rule
ref_fn = getattr(torch_chunk_gated_delta_rule, "__wrapped__", torch_chunk_gated_delta_rule)

print("device", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0),
      "torch", torch.__version__)
import fla.utils as fu
print("fla IS_NVIDIA_HOPPER", fu.IS_NVIDIA_HOPPER, "| IS_NVIDIA_SM100",
      getattr(fu, "IS_NVIDIA_SM100", "?"), "| transformers dispatches to fla:",
      torch_chunk_gated_delta_rule.__name__)

for T in [int(x) for x in (sys.argv[1:] or [256, 4096, 16384])]:
    args = mk(T)
    torch.cuda.synchronize(); t0 = time.time()
    o1, g1 = run(chunk_gated_delta_rule, args)
    torch.cuda.synchronize(); t_fla = time.time() - t0
    o2, g2 = run(ref_fn, args)
    errs = " ".join(f"{n}={rel(a, r):.2e}" for n, a, r in zip("qkvgb", g1, g2))
    print(f"T={T:>6}  fwd_rel={rel(o1, o2):.2e}  grad_rel {errs}  "
          f"fla_fwd+bwd={t_fla:.2f}s  peak={torch.cuda.max_memory_allocated()/2**30:.1f}G")
    del args, o1, g1, o2, g2
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print("FLA_CHECK_DONE")
