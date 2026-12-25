"""Keeps models that training doesn't need right now in RAM instead of VRAM.

With cached latents the VAE only works during previews, and the text encoder has nothing to do once
every caption of the dataset has been encoded (families that encode online keep the results, see
``AnimaFamily.encode_text_for_batch``). Together that is 1.3 GB on Anima -- memory that partial
checkpointing turns into speed: every 0.2 GB is one more block that isn't computed twice.

The VAE is parked for the whole run and fetched for each preview. The text encoder is parked after
an epoch without a new caption; captions that change every epoch (tag shuffle) keep it on the GPU,
and a new caption brings it back by itself.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

#: RAM that has to stay free next to the parked weights
_RAM_RESERVE = 3 * 1024 ** 3


def _device_of(module: Any) -> Optional[torch.device]:
    param = next(module.parameters(), None) if isinstance(module, torch.nn.Module) else None
    return None if param is None else param.device


def _to_ram(module: Any) -> bool:
    """Move a module to RAM; False when it isn't on the GPU or RAM is short."""
    from training.sysmem import available_ram_bytes

    device = _device_of(module)
    if device is None or device.type != "cuda":
        return False
    size = sum(p.numel() * p.element_size() for p in module.parameters())
    free = available_ram_bytes()
    if free is not None and free < size + _RAM_RESERVE:
        return False
    module.to("cpu")
    torch.cuda.empty_cache()
    return True


class IdleModels:
    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self._vae = getattr(ctx.vae, "model", None) if ctx.use_cached else None
        self._text = self._online_text_encoder(ctx)
        self._text_idle = False
        self._misses = -1
        if self._vae is not None and _to_ram(self._vae):
            logger.info("VAE moved to RAM until the next preview (latents are cached)")

    @staticmethod
    def _online_text_encoder(ctx: Any) -> Optional[torch.nn.Module]:
        stack = ctx.text_stack
        encoder = stack[0] if isinstance(stack, tuple) and stack else None
        if not isinstance(encoder, torch.nn.Module) or getattr(encoder, "_train_text_encoder", False):
            return None
        return encoder

    def epoch_start(self) -> None:
        """Park the text encoder if the last epoch needed no new caption."""
        store = getattr(self.ctx.model, "_seen_captions", None)
        if self._text is None or not store:
            return
        settled = bool(store["items"]) and store["hits"] > 0 and store["misses"] == self._misses
        self._misses = store["misses"]
        self._text_idle = settled
        if settled and _to_ram(self._text):
            logger.info("Text encoder moved to RAM: every caption is already encoded")

    def before_preview(self) -> None:
        """The VAE goes back to the GPU; the family's sampler fetches the text encoder itself."""
        if self._vae is not None:
            self._vae.to(self.ctx.device)

    def after_preview(self) -> None:
        if self._vae is not None:
            _to_ram(self._vae)
        if self._text_idle:
            _to_ram(self._text)
