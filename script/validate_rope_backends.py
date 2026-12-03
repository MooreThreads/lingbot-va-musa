#!/usr/bin/env python3
"""Compare the RoPE backends of ``wan_va.modules.rope_fused`` on one device.

Builds the model's own ``WanRotaryPosEmbed`` table and an activation of the model's
``[1, L, heads, head_dim]`` shape, then reports, for every backend that can run here:

* the maximum absolute and relative difference against the fp64 eager expression and
  against the other fused backend, so the implementations are pinned to each other;
* the per-call latency under the muSPACE benchmark protocol (device events, warmup,
  iterations, repeats) for the forward and the forward+backward direction;
* with ``--steps``, an N-step weight trajectory: every backend runs the same update rule
  from the same seed, and the report gives the worst per-step drift against the eager
  trajectory plus the per-step median time. This is the 20-step figure of the ticket.

Usage::

    LINGBOT_ROPE_MODE=kernel LINGBOT_DEVICE=musa \
        python script/validate_rope_backends.py --steps 20
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "wan_va"))

import torch  # noqa: E402

from utils.device import (  # noqa: E402
    default_attn_mode,
    get_torch_device,
    is_torchada_active,
    supports_flex_attention,
    synchronize,
)
from utils.musa_bootstrap import bootstrap_musa  # noqa: E402

from modules.model import WanRotaryPosEmbed  # noqa: E402
from modules.rope_fused import (  # noqa: E402
    FUSED_BACKENDS,
    BackendUnavailable,
    _MU_SPACE,
    _TRITON,
    apply_rotary_emb,
    eager_rotary_emb,
    rope_backend,
)

DEFAULT_HEADS = 24
DEFAULT_HEAD_DIM = 128
DEFAULT_SEQ = 1024
DEFAULT_PATCH = (1, 2, 2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1, help="batch size (B > 1 exercises the kernels' row flattening)")
    parser.add_argument("--seq", type=int, default=DEFAULT_SEQ, help="latent token count")
    parser.add_argument("--heads", type=int, default=DEFAULT_HEADS)
    parser.add_argument("--head-dim", type=int, default=DEFAULT_HEAD_DIM)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--steps", type=int, default=20, help="update steps for the trajectory")
    parser.add_argument(
        "--guards",
        action="store_true",
        help="only run the boundary self-check: every rejected input must raise BackendUnavailable",
    )
    parser.add_argument(
        "--torchada",
        action="store_true",
        help=(
            "require torchada to be active (the repo's default mode) and report how it maps "
            "cuda:N onto MUSA; fails when torchada is absent or disabled"
        ),
    )
    parser.add_argument("--lr", type=float, default=1e-2, help="step size of the trajectory")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2333)
    return parser.parse_args()


def build_case(args: argparse.Namespace, device: torch.device, dtype: torch.dtype):
    """Return ``(x, freqs)`` for the model's real shape and table."""
    rope = WanRotaryPosEmbed(args.head_dim, DEFAULT_PATCH, args.seq)
    # grid_ids is [B, 3, L]: one (frame, height, width) coordinate per latent token.
    side = max(1, int(round(args.seq ** (1 / 3))))
    index = torch.arange(args.seq, dtype=torch.long)
    grid_ids = torch.stack([index // (side * side), (index // side) % side, index % side], dim=0)
    grid_ids = grid_ids.unsqueeze(0).expand(args.batch, -1, -1).to(device)
    freqs = rope(grid_ids)[:, :, None]
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    x = torch.randn(
        args.batch, args.seq, args.heads, args.head_dim, generator=generator, dtype=torch.float32
    ).to(device=device, dtype=dtype)
    return x, freqs


def run_backend(name: str, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    if name == "eager":
        return eager_rotary_emb(x, freqs)
    return FUSED_BACKENDS[name](x, freqs)


def compare(actual: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    a = actual.detach().float()
    b = reference.detach().float()
    diff = (a - b).abs()
    denom = b.abs().clamp_min(1e-6)
    return float(diff.max()), float((diff / denom).max())


def event_module(device: torch.device):
    return torch.musa if device.type == "musa" else torch.cuda


def time_call(call, device: torch.device, args: argparse.Namespace) -> dict[str, float]:
    module = event_module(device)
    for _ in range(args.warmup):
        call()
    synchronize()
    samples = []
    for _ in range(args.repeats):
        start = module.Event(enable_timing=True)
        end = module.Event(enable_timing=True)
        start.record()
        for _ in range(args.iterations):
            call()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / args.iterations)
    return {"p50_ms": statistics.median(samples), "min_ms": min(samples), "max_ms": max(samples)}


def trajectory(
    name: str,
    x: torch.Tensor,
    freqs: torch.Tensor,
    grad_out: torch.Tensor,
    steps: int,
    lr: float,
    device: torch.device,
) -> tuple[list[torch.Tensor], list[float]]:
    """Run ``steps`` updates of ``w <- w - lr * grad`` and return the weights and step times."""
    module = event_module(device)
    weight = x.detach().clone()
    weights: list[torch.Tensor] = []
    times: list[float] = []
    for _ in range(steps):
        weight = weight.detach().requires_grad_(True)
        start = module.Event(enable_timing=True)
        end = module.Event(enable_timing=True)
        start.record()
        (grad,) = torch.autograd.grad(
            run_backend(name, weight, freqs), weight, grad_outputs=grad_out
        )
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        weight = weight.detach() - lr * grad.detach()
        weights.append(weight.clone())
    return weights, times



def guard_self_check(device: torch.device, dtype: torch.dtype) -> int:
    """Every unsupported input must be rejected, not abort the process or corrupt data.

    The Triton lowering pass aborts the whole interpreter on a non-f32 conversion, and a
    table with a head axis is read at the wrong offset, so these cases cannot be caught
    after the launch: they have to be refused up front.
    """
    from modules.rope_fused import BackendUnavailable, _musa_guard, _triton_guard

    def make(batch=1, seq=8, heads=2, dim=8, table_heads=1, table_batch=None,
             table_dtype=torch.complex64):
        table_batch = batch if table_batch is None else table_batch
        x = torch.randn(batch, seq, heads, dim, device=device, dtype=dtype)
        angle = torch.rand(
            table_batch, seq, table_heads, dim // 2, device=device, dtype=torch.float32
        )
        freqs = torch.polar(torch.ones_like(angle), angle).to(table_dtype)
        return x, freqs

    cases = [
        ("complex128 table", _triton_guard, make(table_dtype=torch.complex128)),
        ("table with a head axis", _triton_guard, make(heads=2, table_heads=2)),
        ("odd head dimension", _triton_guard, make(dim=9)),
        ("table batch mismatch", _musa_guard, make(batch=2, table_batch=1)),
    ]
    failures = 0
    print("boundary self-check (each case must raise BackendUnavailable)")
    for label, guard, (x, freqs) in cases:
        reason = guard(x, freqs)
        try:
            if reason is not None:
                raise BackendUnavailable(reason)
            print(f"  {label}: NOT REJECTED")
            failures += 1
        except BackendUnavailable as exc:
            print(f"  {label}: rejected ({exc})")

    # B > 1 must stay supported: the kernels flatten (batch, position) into one row index.
    x, freqs = make(batch=2)
    rejected = _triton_guard(x, freqs)
    print(f"  B=2 activation: {'rejected: ' + rejected if rejected else 'accepted'}")
    if rejected:
        failures += 1
    print(f"boundary self-check: {len(cases)} rejected, failures={failures}")
    return failures


def main() -> int:
    args = parse_args()
    bootstrap_musa()
    device = get_torch_device(0)
    dtype = getattr(torch, args.dtype)
    if args.torchada:
        try:
            import torchada
        except ImportError:
            print(
                "--torchada was requested but torchada is not importable; install it "
                "(pip install torchada) or drop the flag"
            )
            return 2
        if not is_torchada_active():
            print(
                "--torchada was requested but torchada is not active; check whether "
                "LINGBOT_DISABLE_TORCHADA=1 is set"
            )
            return 2
        print(f"torchada {getattr(torchada, '__version__', '?')} active")
        print(f"  torch.device('cuda:0')              -> {torch.device('cuda:0')!r}")
        probe = torch.empty(1, device="cuda:0")
        print(f"  torch.empty(device='cuda:0').device -> {probe.device!r} "
              f"(type {probe.device.type})")
        print(f"  supports_flex_attention() {supports_flex_attention()} | "
              f"default_attn_mode('flex') {default_attn_mode('flex')}")
        del probe
        if torch.device("cuda:0").type != "musa":
            print("  unexpected: torchada did not map cuda:0 onto a MUSA device")
            return 2

    if args.guards:
        os.environ.setdefault("LINGBOT_ROPE_MODE", "kernel")
        return 1 if guard_self_check(device, dtype) else 0
    print(f"device {device} dtype {args.dtype} torchada {is_torchada_active()}")
    print(
        f"LINGBOT_ROPE_MODE={os.environ.get('LINGBOT_ROPE_MODE', 'eager')} "
        f"LINGBOT_ROPE_BACKEND={os.environ.get('LINGBOT_ROPE_BACKEND', '-')}"
    )

    case_x, case_freqs = build_case(args, device, dtype)
    print(
        f"activation {tuple(case_x.shape)} {case_x.dtype}, table {tuple(case_freqs.shape)} "
        f"{case_freqs.dtype}, pairs {case_x.numel() // 2}, x.device.type {case_x.device.type}"
    )

    usable = ["eager"]
    for name in (_MU_SPACE, _TRITON):
        try:
            run_backend(name, case_x, case_freqs)
            synchronize()
            usable.append(name)
        except BackendUnavailable as exc:
            print(f"backend {name}: unavailable ({exc})")
        except Exception as exc:  # noqa: BLE001
            print(f"backend {name}: failed ({type(exc).__name__}: {str(exc)[:160]})")
    print(f"usable backends: {', '.join(usable)}")
    print(f"apply_rotary_emb would use: {rope_backend(case_x, case_freqs)}")

    # --- accuracy, forward -------------------------------------------------------------
    reference = eager_rotary_emb(case_x, case_freqs)
    fused_ref = None
    fused_name = ""
    print("\nforward accuracy")
    for name in usable:
        out = run_backend(name, case_x, case_freqs)
        abs_max, rel_max = compare(out, reference)
        line = f"  {name:9s} vs eager: max_abs {abs_max:.3e} max_rel {rel_max:.3e}"
        if name not in ("eager",) and fused_ref is None:
            fused_ref = out.detach().clone()
            fused_name = name
        elif name not in ("eager",):
            abs2, rel2 = compare(out, fused_ref)
            line += f" | vs {fused_name}: max_abs {abs2:.3e} max_rel {rel2:.3e}"
        print(line)

    # --- accuracy, backward ------------------------------------------------------------
    print("\nbackward accuracy, preallocated upstream gradient")
    grads = {}
    generator = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    grad_out = torch.randn(case_x.shape, generator=generator, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    for name in usable:
        leaf = case_x.detach().clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(
            run_backend(name, leaf, case_freqs), leaf, grad_outputs=grad_out
        )
        grads[name] = grad.detach().clone()
    for name in usable:
        abs_max, rel_max = compare(grads[name], grads["eager"])
        print(f"  {name:9s} vs eager: max_abs {abs_max:.3e} max_rel {rel_max:.3e}")

    # --- latency -----------------------------------------------------------------------
    print(f"\nlatency, warmup {args.warmup} iterations {args.iterations} repeats {args.repeats}")
    timing = {}
    for name in usable:
        leaf = case_x.detach().clone().requires_grad_(True)
        forward = time_call(lambda n=name, w=leaf: run_backend(n, w, case_freqs), device, args)
        backward = time_call(
            lambda n=name, w=leaf: torch.autograd.grad(
                run_backend(n, w, case_freqs), w, grad_outputs=grad_out
            ),
            device,
            args,
        )
        timing[name] = (forward, backward)
        print(
            f"  {name:9s} forward p50 {forward['p50_ms']:.4f} ms "
            f"(min {forward['min_ms']:.4f}, max {forward['max_ms']:.4f}) | "
            f"forward+backward p50 {backward['p50_ms']:.4f} ms"
        )
    for name in usable:
        if name == "eager" or name not in timing:
            continue
        fwd = timing["eager"][0]["p50_ms"] / timing[name][0]["p50_ms"]
        both = timing["eager"][1]["p50_ms"] / timing[name][1]["p50_ms"]
        print(f"  speedup {name:9s} forward {fwd:.2f}x | forward+backward {both:.2f}x")

    # --- N-step trajectory -------------------------------------------------------------
    if args.steps > 1:
        print(f"\n{args.steps}-step trajectory, w <- w - {args.lr} * grad")
        eager_weights, _ = trajectory(
            "eager", case_x, case_freqs, grad_out, args.steps, args.lr, device
        )
        for name in usable:
            weights, times = trajectory(
                name, case_x, case_freqs, grad_out, args.steps, args.lr, device
            )
            worst_abs = 0.0
            worst_rel = 0.0
            for step, weight in enumerate(weights):
                abs_max, rel_max = compare(weight, eager_weights[step])
                worst_abs = max(worst_abs, abs_max)
                worst_rel = max(worst_rel, rel_max)
            print(
                f"  {name:9s} worst drift vs eager: max_abs {worst_abs:.3e} "
                f"max_rel {worst_rel:.3e} | per-step median {statistics.median(times):.4f} ms "
                f"(min {min(times):.4f}, max {max(times):.4f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
