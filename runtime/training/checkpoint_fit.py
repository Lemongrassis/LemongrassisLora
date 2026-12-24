"""How many blocks can skip gradient checkpointing: decided from the VRAM that is really free.

A checkpointed block is computed twice (forward again during backward). A block that keeps its
activations instead saves that second pass but holds memory until its backward. A fixed share of
blocks can't be right for every card and image size: one block too many and Windows starts moving
VRAM into system RAM, which made steps six times slower on a 12 GB card.

So the count is measured. The first steps run fully checkpointed, then with a couple of blocks
exempt; the difference is what one block costs for this image size. From then on, before every
forward, as many leading blocks are exempt as fit into the memory free at that moment. Programs
opened or closed during training move the count, and so does the image size.

The result of training doesn't depend on the count: checkpointing only recomputes.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

_GIB = 1024 ** 3
#: VRAM left alone: allocator fragments, other programs' spikes. Windows starts paging a little
#: before the card is nominally full.
MARGIN_BYTES = int(0.8 * _GIB)
#: Blocks exempt during the measuring step
_PROBE = 2
#: Forwards before measuring: compilation and first-time allocations happen in them
_WARMUP = 1


class CheckpointFit:
    """Call order per micro-batch: ``before_forward`` → forward → ``after_forward`` → backward → ``after_backward``."""

    def __init__(self, model: torch.nn.Module, limit: int, device: Any, *, margin: int = MARGIN_BYTES) -> None:
        self.model = model
        self.limit = int(limit)
        self.device = torch.device(device)
        self.margin = int(margin)
        self.skip = 0
        self._calls = 0
        self._size = 0
        self._start = 0
        self._held = 0
        self._base: Optional[tuple[float, float]] = None  # (held, peak) bytes per latent pixel, all checkpointed
        self._block: Optional[float] = None               # bytes per latent pixel for one exempt block
        self._logged = -1
        self._apply(0)

    # ------------------------------------------------------------------ hooks for the loop
    def before_forward(self, size: int) -> None:
        """``size``: latent pixels of the batch (batch x height x width)."""
        self._size = max(1, int(size))
        self._calls += 1
        if self._block is not None:
            count = self._fitting()
        elif self._base is not None:
            count = min(_PROBE, self.limit)
        else:
            count = 0
        self._apply(count)
        self._start = torch.cuda.memory_allocated(self.device)
        if self._block is None:
            torch.cuda.reset_peak_memory_stats(self.device)

    def after_forward(self) -> None:
        self._held = torch.cuda.memory_allocated(self.device) - self._start

    def after_backward(self) -> None:
        if self._block is not None or self._calls <= _WARMUP:
            return
        held = max(0, self._held) / self._size
        if self._base is None:
            peak = torch.cuda.max_memory_allocated(self.device) - self._start
            self._base = (held, max(0, peak) / self._size)
        elif self.skip:
            block = (held - self._base[0]) / self.skip
            if block <= self._base[0] / max(1, len(self.model.blocks)):
                return  # less than the one tensor a checkpointed block keeps: a bad reading, measure again
            self._block = block
            logger.info("checkpointing fit: one block without checkpointing costs %.2f GB at this image size",
                        self._block * self._size / _GIB)

    # ------------------------------------------------------------------ internals
    def _free(self) -> int:
        free, _total = torch.cuda.mem_get_info(self.device)
        cached = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        return int(free) + int(cached)

    def _fitting(self) -> int:
        spare = self._free() - self.margin - self._base[1] * self._size
        return max(0, min(self.limit, int(spare // (self._block * self._size))))

    def _apply(self, count: int) -> None:
        self.skip = count
        self.model.checkpoint_skip_blocks = count  # read by the family's forward
        if self._block is not None and abs(count - self._logged) >= 3:
            self._logged = count
            logger.info("checkpointing fit: %d of %d blocks run without checkpointing", count, len(self.model.blocks))


def partial_checkpoint_blocks(total: int, skip_pct: int, swapped: int = 0) -> int:
    """How many leading blocks run without checkpointing under partial checkpointing.

    Only the leading blocks are exempt: block swap offloads the trailing
    ``swapped`` blocks, and those must stay checkpointed -- without the
    recompute, autograd would keep references to the shared GPU slot buffers
    that the next swapped block overwrites.
    """
    skip = total * max(0, min(100, int(skip_pct))) // 100
    return max(0, min(skip, total - max(0, int(swapped))))
