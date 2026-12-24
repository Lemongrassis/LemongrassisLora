"""Per-block ``torch.compile`` for the DiT (``compile_blocks``).

Every backbone block runs the same code, so the blocks share the compiled result: the first step
compiles one block (twice: the very first block gets an input without gradient), the second
distinct image size compiles once more with free sizes, and nothing after that. That takes a
minute or two at the start of a run, less when the same model was compiled before (PyTorch keeps
the result on disk), and every later step is faster.

Measured on an RTX 4070 Ti at 1024 px: Anima 1.74 -> 1.47 s per image, Krea 2 INT8 7.9 -> 7.2 s.
On Windows PyTorch 2.15 or newer matters here: older builds have no Flash Attention, and compiled
blocks use PyTorch's own attention (Anima: 1.45 s with 2.11, 1.17 s with 2.16).

Only training steps run compiled. Previews call the original forward: other sizes and batch
layout, few steps, not worth compiling.

Offloaded blocks (``block_swap``) are compiled too: their weights are inputs of the compiled code
and the hooks that move them sit around the block call, outside of it.

The result is the same computation; a block that can't be compiled falls back to the plain
forward with a warning instead of stopping the run.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

#: Compiled variants kept per block code (sizes x dropout / DOP / batch-tail variants). At
#: PyTorch's default of 8 the ninth variant would silently switch compilation off.
_VARIANTS = 64
_ACTIVATION_BUDGET = 0.5
#: Forward passes a run needs to win back the time compiling takes
_WORTH_IT = 300


def compile_requested(args: Any, family: Any) -> bool:
    """compile_blocks is on and usable here.

    The capability marks families whose block forward traces as a whole and doesn't compile again
    for every caption length.
    """
    if not bool(getattr(args, "compile_blocks", False)):
        return False
    if "compile_blocks" not in family.spec.capabilities:
        return False
    # NaViT packs have a different layout every step: each one would compile again
    if bool(getattr(args, "navit_packing", False)):
        return False
    planned = int(getattr(args, "max_steps", 0) or 0) * max(1, int(getattr(args, "grad_accum", 1) or 1))
    return not 0 < planned < _WORTH_IT


def compile_blocks(model: torch.nn.Module, **compile_kwargs: Any) -> int:
    """Compile the blocks in place; returns how many."""
    blocks = list(model.blocks)

    config = torch._dynamo.config
    config.cache_size_limit = max(int(config.cache_size_limit), _VARIANTS)
    config.accumulated_cache_size_limit = max(int(config.accumulated_cache_size_limit), _VARIANTS * len(blocks))
    config.suppress_errors = True

    # What a block without checkpointing keeps for its backward: half the budget costs less than
    # half the memory (0.2 GB instead of 0.45 GB per Anima block at 1024) and only the cheapest
    # operations are computed again. Checkpointed blocks aren't affected.
    torch._functorch.config.activation_memory_budget = _ACTIVATION_BUDGET

    _prepare_rotations(model)
    for block in blocks:
        # MOSS keeps its checkpointing wrapper in forward(): the computation itself is _forward()
        name = "_forward" if hasattr(block, "_forward") else "forward"
        plain = getattr(block, name)
        compiled = torch.compile(plain, **compile_kwargs)
        setattr(block, name, _train_only(block, plain, compiled))
    logger.info("compile_blocks: %d blocks. The first steps are slow while the code is being built", len(blocks))
    return len(blocks)


def _prepare_rotations(model: torch.nn.Module) -> None:
    """Build the ConvRot rotation matrices of an INT8 base before tracing.

    They are cached on first use. Filled in during a compiled forward, the cache would change
    between the forward and its checkpointing recompute, which then compile to different code and
    training stops with a CheckpointError (seen in ai-toolkit, December 2026).
    """
    sizes = {int(m._convrot_groupsize) for m in model.modules() if hasattr(m, "_convrot_groupsize")}
    if not sizes or not torch.cuda.is_available():
        return
    from modeling.convrot_kernels import _build_hadamard

    device = torch.empty(0, device="cuda").device
    for size in sizes:
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            _build_hadamard(size, device=device, dtype=dtype)


def _train_only(block: torch.nn.Module, plain, compiled):
    @functools.wraps(plain)
    def forward(*args, **kwargs):
        run = compiled if block.training and torch.is_grad_enabled() else plain
        return run(*args, **kwargs)

    return forward
