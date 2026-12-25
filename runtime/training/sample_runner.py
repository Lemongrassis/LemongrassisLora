"""Periodic sampling helper -- eliminates 3 near-line-for-line duplicated sample
blocks from the original main().

Extracted from main() L550-594 / L757-795 / L840-872 (ADR 0003 PR-B + memory P0).

Public:
- run_sample -- a single sample: reads args.sample_* parameters + calls
  sample_image + saves + wandb + monitor. All callers share the PPSF
  averaged-weights switch, the model.eval/train bracketing, and the
  exception fallback logic.
"""

from __future__ import annotations

import logging
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Iterator, Optional

import torch

from training.context import TrainingContext
from utils.optimizer_utils import optimizer_eval_mode


logger = logging.getLogger(__name__)


def save_image(image, path: Path) -> None:
    """Write next to the target and rename: Studio lists the folder and serves a file the moment it
    appears, and a half-written image breaks that response."""
    tmp = path.with_name(path.name + ".part")
    try:
        image.save(tmp, format="PNG")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _edit_references(ctx: TrainingContext) -> list:
    """Preview inputs: the example tied to this preview prompt, else
    edit_sample_control[_2], else the first example's input images."""
    from PIL import Image

    tied = getattr(ctx, "current_sample_refs", None)
    if tied:
        out = []
        for path in tied:
            with Image.open(path) as image:
                out.append(image.convert("RGB"))
        return out
    samples = getattr(getattr(ctx, "base_dataset", None), "samples", None) or []
    first = next((s.get("controls") for s in samples if s.get("controls")), None) or []
    out = []
    for index, key in enumerate(("edit_sample_control", "edit_sample_control_2")):
        if index >= max(1, len(first)):
            break
        path = str(getattr(ctx.args, key, "") or "") or (str(first[index]) if index < len(first) else "")
        if not path or not Path(path).is_file():
            logger.warning("edit preview: input image %d not found (%s), previews run without references",
                           index + 1, path or "none")
            return []
        with Image.open(path) as image:
            out.append(image.convert("RGB"))
    return out


@contextmanager
def preview_base_scope(ctx: TrainingContext) -> Iterator[bool]:
    """Keep the preview base (Krea2 Turbo, MOSS Turbo LoRA) swapped in for the body.

    Yields False when it can't be swapped in (the training weights are intact;
    previews are skipped rather than drawn on the training base with Turbo
    settings). Without a preview base, or nested inside another scope, it's a
    no-op yielding True. Restoring the training weights happens on exit; if
    that fails the error propagates and stops training.
    """
    base = getattr(ctx, "preview_base", None)
    if base is None or base.active:
        yield True
        return
    with ExitStack() as stack:
        try:
            stack.enter_context(base.swapped())
        except base.Unavailable as exc:
            logger.warning("Preview base %s could not be loaded, preview skipped: %s",
                           base.preview_path.name, exc)
            ctx.emit(f"Preview skipped: {base.preview_path.name} could not be loaded")
            yield False
            return
        yield True


def run_sample(
    ctx: TrainingContext,
    *,
    prompt: str,
    sample_path: Path,
    wandb_key: Optional[str] = None,
    wandb_caption: Optional[str] = None,
    wandb_step: Optional[int] = None,
    seed_offset: int = 0,
) -> None:
    """Run one sample and save it to sample_path.

    - PPSF: samples using the averaged weights during training, then switches back to training weights afterward
    - Exception fallback: a sampling error must not interrupt training, only logs a warning
    - wandb: log_image is called if wandb_key is given; caption / step are passed along too
    - monitor_state.json: always tries to push sample_path to the frontend preview
    - seed_offset: in baseline mode, offset by i so multiple test prompts produce different images
    - preview base (Krea2 Turbo, MOSS Turbo LoRA): swapped in around the sample, with its own steps / guidance

    sample_path must be decided by the caller (baseline numbering / step /
    epoch is not this function's concern).
    """
    with preview_base_scope(ctx) as ready:
        if ready:
            _draw_sample(
                ctx, prompt=prompt, sample_path=sample_path, wandb_key=wandb_key,
                wandb_caption=wandb_caption, wandb_step=wandb_step, seed_offset=seed_offset,
            )


def _draw_sample(
    ctx: TrainingContext,
    *,
    prompt: str,
    sample_path: Path,
    wandb_key: Optional[str],
    wandb_caption: Optional[str],
    wandb_step: Optional[int],
    seed_offset: int,
) -> None:
    args = ctx.args
    # resolution may be a list (multi-resolution); the sample preview uses the first (base) resolution.
    _res = args.resolution
    base_reso = int(_res[0]) if isinstance(_res, (list, tuple)) and _res else int(_res)
    s_w = int(getattr(args, "sample_width", 0) or 0) or base_reso
    s_h = int(getattr(args, "sample_height", 0) or 0) or base_reso
    # Must be a multiple of align_px (VAE stride 8 x patch_spatial 2 = 16),
    # otherwise cosmos_predict2's spatial_patch assertion fails
    spec = ctx.family.spec
    _align = spec.latent.align_px
    s_w = max(_align, (s_w // _align) * _align)
    s_h = max(_align, (s_h // _align) * _align)
    # Edit training: previews edit a source image, at its aspect ratio and the configured area.
    references = _edit_references(ctx) if bool(getattr(args, "edit_mode", False)) else []
    if references:
        from training.families.anima.sampling import reference_size

        s_w, s_h = reference_size(references[0], s_w * s_h, _align)
    s_cfg_value = getattr(args, "sample_cfg_scale", spec.sampling.default_cfg)
    s_cfg = float(spec.sampling.default_cfg if s_cfg_value is None else s_cfg_value)
    s_neg = str(getattr(args, "sample_negative_prompt", "") or "")
    s_seed = int(getattr(args, "sample_seed", 0) or 0)
    s_steps = int(
        getattr(args, "sample_infer_steps", spec.sampling.default_steps)
        or spec.sampling.default_steps
    )
    s_sampler = str(
        getattr(args, "sample_sampler_name", spec.sampling.default_sampler)
        or spec.sampling.default_sampler
    )
    s_sched = str(
        getattr(args, "sample_scheduler", spec.sampling.default_scheduler)
        or spec.sampling.default_scheduler
    )
    sample_kwargs = {"sampler_name": s_sampler, "scheduler": s_sched}
    # Turbo previews: the steps / guidance they are distilled for, plus what the base fixes
    preview_base = getattr(ctx, "preview_base", None)
    if preview_base is not None:
        s_steps = int(getattr(args, "sample_turbo_steps", 8) or 8)
        s_cfg = float(getattr(args, "sample_turbo_cfg", 1.0) or 1.0)
        sample_kwargs.update(preview_base.sample_kwargs)

    # T-LoRA: matches ControlGenAI/T-LoRA's official inference -- the sample
    # stage should not apply the timestep mask. The official inferencer
    # doesn't pass sigma_mask, and the forward falls back to an all-ones
    # mask internally = full-rank inference. This explicitly clears the
    # training-state PR's mask; the next on_step_begin will write it again
    # from sigma_t, so no restore is needed afterward.
    # Non-tlora adapters (lokr / loha / lora) don't have this method; getattr returns None and it's skipped safely.
    clear_fn = getattr(ctx.injector, "clear_timestep_mask", None)
    if callable(clear_fn):
        clear_fn()

    was_training = bool(getattr(ctx.model, "training", True))
    # Return allocator fragments accumulated during training (reserved
    # segments from multiple bucket shapes) before sampling. The sample
    # resolution != the training bucket shape -> sampling activations are a
    # fresh allocation; without cleanup, the momentary commit of "training
    # reserved + new sampling segment" can blow past the dedicated VRAM
    # limit, which makes WDDM demote training tensors to shared memory
    # (= system RAM) -- after which every training step goes over PCIe,
    # showing up as sustained stutter for the whole machine after sampling
    # (while the VRAM/RAM numbers look stable). Settling and resetting the
    # peak of "the previous training segment" here, right before sampling,
    # means the number reported after sampling is the pure sampling-period
    # peak -- the two numbers together answer "is this card enough".
    _log_vram_watermark("before sampling", peak_label="training step")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    preview_strength = float(getattr(args, "moss_sample_lora_strength", 1.0))
    set_strength = getattr(ctx.injector, "set_multiplier", None) if preview_strength != 1.0 else None
    if set_strength is not None:
        set_strength(preview_strength)
    idle = getattr(ctx, "idle_models", None)
    try:
        if idle is not None:
            idle.before_preview()
        with optimizer_eval_mode(ctx.optimizer):
            ctx.model.eval()
            if s_seed:
                torch.manual_seed(s_seed + seed_offset)
            img = ctx.family.sample_image(
                ctx.model, ctx.vae, ctx.text_stack,
                prompt, height=s_h, width=s_w, steps=s_steps, cfg_scale=s_cfg,
                negative_prompt=s_neg,
                device=ctx.device, dtype=ctx.dtype,
                seed=(s_seed + seed_offset) if s_seed else None,
                **({"reference_images": references} if references else {}),
                **sample_kwargs,
            )
            save_image(img, sample_path)
            ctx.emit(f"Sample saved: {sample_path.name}")
            if wandb_key and ctx.wandb_monitor.log_samples:
                ctx.wandb_monitor.log_image(
                    wandb_key,
                    sample_path,
                    caption=wandb_caption or prompt,
                    step=wandb_step,
                )
            if ctx.monitor_server:
                try:
                    from train_monitor import update_monitor
                    update_monitor(sample_path=sample_path)
                except Exception:
                    pass
    except Exception as exc:
        logger.warning("Sampling failed, skipped this preview, training not interrupted: %s", exc, exc_info=True)
    finally:
        if set_strength is not None:
            set_strength(1.0)
        if was_training:
            ctx.model.train()
        else:
            ctx.model.eval()
        if idle is not None:
            idle.after_preview()
        # Return the new shape's allocation from the sampling period, so the allocator is clean when training resumes
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _log_vram_watermark("after sampling", peak_label="sampling period")


def _log_vram_watermark(stage: str, *, peak_label: str = "") -> None:
    """One log line for VRAM watermarks before/after sampling:
    alloc/reserved (torch's view) + whole-card (NVML).

    The change in the gap between reserved and whole-card is used to spot a
    WDDM demote (when the shared-memory curve jumps, torch's own numbers
    still look stable).

    ``peak_label``: also reports **the previous segment's peak**
    (the `max_memory_allocated` high watermark) and resets the counter.
    An instantaneous reading can't reveal a spike within a segment -- the
    training-step steady state and the sampling-period peak can differ by
    several GB, and it's the peak, not the steady state, that decides
    "is this card enough" (especially important with block swap: once the
    resident amount drops, the sampling period becomes the new ceiling).
    Fails silently -- logging must never block training."""
    try:
        if not torch.cuda.is_available():
            return
        alloc = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        line = f"[{stage}] VRAM alloc={alloc:.1f}GB reserved={reserved:.1f}GB"
        if peak_label:
            peak = torch.cuda.max_memory_allocated() / 1e9
            line += f" | {peak_label} peak={peak:.1f}GB"
            torch.cuda.reset_peak_memory_stats()
        try:
            import pynvml

            pynvml.nvmlInit()
            try:
                info = pynvml.nvmlDeviceGetMemoryInfo(
                    pynvml.nvmlDeviceGetHandleByIndex(0))
                line += f" whole-card={info.used / 1e9:.1f}GB"
            finally:
                pynvml.nvmlShutdown()
        except Exception:
            pass
        logger.info(line)
    except Exception:
        pass
