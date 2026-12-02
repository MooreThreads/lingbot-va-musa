"""Fused 3D rotary position embedding for the MUSA backend.

Motivation
----------
``WanAttention.forward`` applied RoPE with

    view_as_complex(x.to(float64).reshape(B, L, H, -1, 2)) * freqs

The rank-0 profiler trace of a 20-step run attributes 2.391 s across 1800 calls
to ``launch_uncontig_kernel<mul_tensor<c10::complex<double>>>``, i.e. about
156 GB/s, roughly 10% of the 1600 GB/s HBM peak, plus 0.41 s of bf16<->fp64
casts. The traffic is high because every element is widened to a 16-byte
complex128 value and read back.

Two fused implementations replace that chain, and both read the bf16 tensor and
the fp32 cos/sin pair directly:

``mu_space``
  ``mu_space.ops.rope_3d``, the muSPACE MUSA C kernel. It needs a MUSA tensor
  (``device.type == "musa"``) and a contiguous ``[B, L, H, D]`` activation with
  an even ``D``; it carries its own autograd backward.
``triton``
  A single Triton kernel, used when muSPACE is not installed. Its backward is
  the same launch with ``SIGN = -1``.

``eager`` is always available and is the exact expression the model used
before, so applying this module alone changes no numerics.

Semantics
---------
The rotation pairs are adjacent elements of the last dimension (``x[..., 2j]``
and ``x[..., 2j+1]`` for ``j < D/2``), and ``freqs`` is the complex64 tensor
produced by ``WanRoPE.forward`` (``torch.polar(1, angle)``), so ``cos`` is
``freqs.real`` and ``sin`` is ``freqs.imag``.

The 2x2 rotation block ``[[c, -s], [s, c]]`` is orthogonal, so the transpose
that backward needs is the same rotation with ``s -> -s``:

    forward : y0 = x0*c - x1*s ;  y1 = x0*s + x1*c
    backward: gx0 = g0*c + g1*s ; gx1 = -g0*s + g1*c   (forward with -s)

Environment
-----------
``LINGBOT_ROPE_MODE``
  ``eager`` (default) reproduces the original fp64 complex-multiply chain.
  ``kernel`` uses the best available fused implementation and falls back to
  ``eager`` when neither can be loaded or launched. ``LINGBOT_ROPE_BACKEND``
  pins one fused backend (``mu_space`` or ``triton``) for A/B measurements.

Autograd
--------
A raw kernel launch into ``torch.empty_like(x)`` is invisible to autograd: the
result is a leaf with ``requires_grad=False`` and ``grad_fn=None``, so the
attention gradients would never reach ``to_q``/``to_k`` while the forward
stayed numerically correct. The muSPACE operator and ``_FusedRoPE`` both close
that gap.
"""

from __future__ import annotations

import os
import warnings

import torch

__all__ = ["apply_rotary_emb", "eager_rotary_emb", "rope_backend", "FUSED_BACKENDS", "BackendUnavailable"]

_MU_SPACE = "mu_space"
_TRITON = "triton"
_EAGER = "eager"

_WARNED = set()


class BackendUnavailable(RuntimeError):
    """Raised when a fused backend cannot be used for this call."""


def eager_rotary_emb(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Original implementation: fp64 complex multiply. Kept as the reference."""
    x_out = torch.view_as_complex(
        x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2)
    )
    x_out = torch.view_as_real(x_out * freqs).flatten(3)
    return x_out.to(x.dtype)


# --------------------------------------------------------------------------------------
# muSPACE MUSA kernel
# --------------------------------------------------------------------------------------


_ROPE_3D = None
_ROPE_3D_RESOLVED = False


def _load_rope_3d():
    """Return muSPACE's ``rope_3d``, or ``None`` when muSPACE is not installed.

    The operator is part of muSPACE's public API and is re-exported from the package
    root, so prefer ``from mu_space import rope_3d``. The submodule path is kept as a
    fallback because it is the only route in wheels built before that re-export landed
    (and a root-only lookup would turn a working install into a silent Triton fallback).
    """
    global _ROPE_3D, _ROPE_3D_RESOLVED
    if _ROPE_3D_RESOLVED:
        return _ROPE_3D
    _ROPE_3D_RESOLVED = True
    try:
        from mu_space import rope_3d as rope_3d_fn  # noqa: PLC0415 - optional dependency
    except ImportError:
        try:
            from mu_space.ops import rope_3d as rope_3d_fn  # noqa: PLC0415
        except ImportError:
            return None
    _ROPE_3D = rope_3d_fn
    return _ROPE_3D


def _mu_space_available() -> bool:
    return _load_rope_3d() is not None


def _mu_space_rotary_emb(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Rotate with the muSPACE MUSA kernel; ``rope_3d`` supplies the backward."""
    rope_3d = _load_rope_3d()
    if rope_3d is None:
        raise BackendUnavailable("mu_space is not importable")
    # The kernel is a MUSA kernel: its FFI entry refuses any other device, and a
    # torchada-mapped ``cuda:N`` tensor is not a MUSA tensor there, so require the
    # plain torch_musa device type instead of probing the call.
    if x.device.type != "musa":
        raise BackendUnavailable(f"mu_space needs a musa tensor, got {x.device.type}")
    if x.dim() != 4 or x.shape[-1] % 2 or not torch.is_complex(freqs):
        raise BackendUnavailable("unsupported shape or table dtype for mu_space")

    return rope_3d(x if x.is_contiguous() else x.contiguous(), freqs, backend="musa")


# --------------------------------------------------------------------------------------
# Triton kernel
# --------------------------------------------------------------------------------------


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


if _triton_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _rope_kernel(
        x_ptr,
        cs_ptr,
        y_ptr,
        n_pairs,
        D2,
        H,
        s_l,
        s_h,
        s_d,
        s_cl,
        BLOCK: tl.constexpr,
        SIGN: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_pairs
        j = offs % D2
        t = offs // D2
        head = t % H
        pos = t // H

        cs = cs_ptr + pos * s_cl + 2 * j
        cos_v = tl.load(cs, mask=mask, other=1.0)
        # SIGN is +1 for the forward rotation and -1 for its transpose
        sin_v = tl.load(cs + 1, mask=mask, other=0.0) * SIGN

        off = pos * s_l + head * s_h + 2 * j * s_d
        x0 = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + off + s_d, mask=mask, other=0.0).to(tl.float32)

        out_ty = y_ptr.dtype.element_ty
        tl.store(y_ptr + off, (x0 * cos_v - x1 * sin_v).to(out_ty), mask=mask)
        tl.store(y_ptr + off + s_d, (x0 * sin_v + x1 * cos_v).to(out_ty), mask=mask)

    def _launch(x: torch.Tensor, cs: torch.Tensor, sign: float) -> torch.Tensor:
        """Launch the kernel. ``x`` must already be contiguous and 4-D."""
        B, L, H, D = x.shape
        D2 = D // 2
        y = torch.empty_like(x)
        n_pairs = B * L * H * D2
        if n_pairs == 0:
            return y
        BLOCK = 1024
        grid = (triton.cdiv(n_pairs, BLOCK),)
        _rope_kernel[grid](
            x,
            cs,
            y,
            n_pairs,
            D2,
            H,
            x.stride(1),
            x.stride(2),
            x.stride(3),
            cs.stride(1),
            BLOCK=BLOCK,
            SIGN=sign,
            num_warps=4,
        )
        return y

    class _FusedRoPE(torch.autograd.Function):
        """Fused RoPE that participates in the autograd graph."""

        @staticmethod
        def forward(ctx, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
            cs = torch.view_as_real(freqs.contiguous())
            ctx.save_for_backward(cs)
            return _launch(x, cs, 1.0)

        @staticmethod
        def backward(ctx, grad_y: torch.Tensor):
            (cs,) = ctx.saved_tensors
            grad_x = _launch(grad_y.contiguous(), cs, -1.0)
            # freqs is a precomputed cos/sin table, never a parameter
            return grad_x, None

    def _triton_rotary_emb(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[0] != 1 or not torch.is_complex(freqs):
            raise BackendUnavailable("unsupported shape for the Triton rope kernel")
        if not x.is_contiguous():
            x = x.contiguous()
        if x.requires_grad or x.grad_fn is not None:
            return _FusedRoPE.apply(x, freqs)
        # inference / eval: no graph to build
        return _launch(x, torch.view_as_real(freqs.contiguous()), 1.0)

else:

    def _triton_rotary_emb(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        raise BackendUnavailable("triton is not importable")


# --------------------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------------------

FUSED_BACKENDS = {_MU_SPACE: _mu_space_rotary_emb, _TRITON: _triton_rotary_emb}


def _warn_once(backend: str, exc: BaseException) -> None:
    key = (backend, type(exc).__name__)
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(
        "%s rope backend unavailable (%s: %s); falling back to the fp64 eager path"
        % (backend, type(exc).__name__, exc)
    )


def _requested_backends() -> list[str]:
    pinned = os.environ.get("LINGBOT_ROPE_BACKEND", "").strip().lower()
    if pinned in FUSED_BACKENDS:
        return [pinned]
    if pinned:
        raise ValueError(
            "LINGBOT_ROPE_BACKEND must be one of %s, got %r"
            % (", ".join(sorted(FUSED_BACKENDS)), pinned)
        )
    # muSPACE first: it is the native kernel this integration exists for.
    return [_MU_SPACE, _TRITON]


def rope_backend(x: torch.Tensor | None = None, freqs: torch.Tensor | None = None) -> str:
    """Return the backend ``apply_rotary_emb`` would use, without running it.

    ``LINGBOT_ROPE_MODE=eager`` reports ``eager``. Otherwise the first fused backend that
    reports itself usable for ``x``/``freqs`` is returned; when both decline, ``eager``.
    """

    if os.environ.get("LINGBOT_ROPE_MODE", "eager").strip().lower() != "kernel":
        return _EAGER
    for name in _requested_backends():
        if name == _MU_SPACE:
            if not _mu_space_available():
                continue
            if x is not None and x.device.type != "musa":
                continue
            return name
        if name == _TRITON and _triton_available():
            return name
    return _EAGER


def apply_rotary_emb(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Apply 3D RoPE eagerly or with the best available fused kernel."""

    if os.environ.get("LINGBOT_ROPE_MODE", "eager").strip().lower() != "kernel":
        return eager_rotary_emb(x, freqs)
    for name in _requested_backends():
        backend = FUSED_BACKENDS[name]
        try:
            return backend(x, freqs)
        except BackendUnavailable:
            continue
        except Exception as exc:  # noqa: BLE001 - a launch failure must not stop training
            _warn_once(name, exc)
            continue
    return eager_rotary_emb(x, freqs)
