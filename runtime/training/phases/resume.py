"""resume_phase: progress init + state recovery + signal registration + step 0 baseline sampling.

Extracted from main() L439-594 (ADR 0003 PR-B).
"""

from __future__ import annotations

import logging
import os
import signal
import time
from pathlib import Path

from training.bootstrap import init_progress
from training.context import TrainingContext
from training.observability import render_curve_panel
from training.sample_runner import preview_base_scope, run_sample
from training.snapshot import build_auto_epoch_config_path, build_auto_epoch_state_path, emit_event
from training.state import load_training_state


logger = logging.getLogger(__name__)


def _edit_preview_examples(ctx: TrainingContext, limit: int = 3) -> list[tuple[str, list]]:
    """(text, input image paths) of the first ``limit`` distinct edit examples."""
    base = getattr(ctx, "base_dataset", None)
    picks: list[tuple[str, list]] = []
    seen: set[str] = set()
    for sample in getattr(base, "samples", None) or []:
        key = str(sample["image"])
        if key in seen or not sample.get("controls"):
            continue
        seen.add(key)
        picks.append((base.caption_for_sample(sample), list(sample["controls"])))
        if len(picks) >= limit:
            break
    return picks


def run(ctx: TrainingContext) -> None:
    """
    - init_progress + optional Rich Live (incl. loss curve panel)
    - if --resume-state is set: load_training_state + restore monitor's historical loss
    - register SIGINT -> ctx.handle_interrupt
    - prepare the sample_prompts list (multi-character rotation)
    - run baseline sampling when global_step==0 (up to 3 prompts)
    """
    args = ctx.args

    # Initialize the progress display
    ctx.progress, ctx.task_id, progress_kind = init_progress(not args.no_progress, ctx.total_steps)
    ctx.use_rich = progress_kind == "rich"
    ctx.use_plain = ctx.progress == "plain"
    ctx.live = None
    ctx.loss_history = []
    ctx.speed_ema = None

    if ctx.use_rich:
        try:
            from rich.console import Group
            from rich.live import Live
            curve_panel = None
            if args.loss_curve_steps > 0 and not args.no_live_curve:
                curve_panel = render_curve_panel([], width=min(60, args.loss_curve_steps), height=10)
            group = Group(ctx.progress, curve_panel) if curve_panel is not None else Group(ctx.progress)
            ctx.live = Live(group, refresh_per_second=10)
            ctx.live.start()
        except Exception:
            ctx.live = None
            ctx.progress.start()

    # Initial training loop state
    ctx.global_step = 0
    ctx.start_epoch = 0
    ctx.resume_batch_offset = 0

    # Restore from training state (resume from checkpoint)
    if getattr(args, "resume_state", "") and Path(args.resume_state).exists():
        _extras: dict = {}
        # Extend (queue action): the optimizer state is loaded in full, only its
        # learning rate stays at the value chosen for the extension (the state
        # would bring back the stored one).
        extend_lr = bool(getattr(args, "extend_constant_lr", False)) and ctx.optimizer is not None
        fresh_lrs = [g.get("lr") for g in ctx.optimizer.param_groups] if extend_lr else []
        (
            ctx.start_epoch, ctx.global_step, ctx.loss_history, saved_monitor_state,
            ctx.resume_batch_offset,
        ) = load_training_state(
            args.resume_state, ctx.injector, ctx.optimizer, ctx.scheduler,
            timestep_sampler=ctx.timestep_sampler,
            sra_aligner=ctx.sra_aligner,
            scaler=ctx.scaler,
            expected_family=ctx.family.spec.family_id,
            ema=ctx.ema,
            extras_out=_extras,
        )
        for _name in ("loss_watch", "adaptive_lr"):
            _obj = getattr(ctx, _name, None)
            if _obj is not None and _extras.get(_name):
                _obj.load_state_dict(_extras[_name])
        if extend_lr:
            for g, lr in zip(ctx.optimizer.param_groups, fresh_lrs):
                if lr is not None:
                    g["lr"] = lr
                    g["initial_lr"] = lr
            ctx.emit(f"Extended run: learning rate set to {args.learning_rate:g}")
        ctx.emit(f"Resumed training from checkpoint: epoch={ctx.start_epoch}, step={ctx.global_step}")

        # Restore the monitor panel's historical data (loss curve etc.)
        if ctx.monitor_server and saved_monitor_state:
            try:
                from train_monitor import restore_monitor_state
                restore_monitor_state(
                    losses=saved_monitor_state.get("losses"),
                    lr_history=saved_monitor_state.get("lr_history"),
                    optimizer_metrics_history=saved_monitor_state.get("optimizer_metrics_history"),
                    epoch=ctx.start_epoch,
                    step=ctx.global_step,
                    total_steps=ctx.total_steps,
                )
                ctx.emit(f"Monitor panel history restored: {len(saved_monitor_state.get('losses', []))} loss points")
            except Exception as e:
                ctx.emit(f"Monitor data restore failed: {e}")

        # ADR §`_on_line` recognizes this event and cleans up the previous pause file pair (wired up via PR-3 cmd_builder).
        emit_event("resume_state_loaded", {"path": str(args.resume_state)})

        # The auto_epoch_state.pt we just resumed from is already a valid pause
        # point: adopt it so pausing works right away instead of staying locked
        # until the next epoch ends (and handle_interrupt doesn't downgrade a
        # pause in that window to a cancel).
        auto_state_path = build_auto_epoch_state_path(ctx.auto_state_dir())
        auto_config_path = build_auto_epoch_config_path(ctx.auto_state_dir())
        try:
            same_file = Path(args.resume_state).resolve() == auto_state_path.resolve()
        except OSError:
            same_file = False
        if same_file and auto_config_path.exists():
            ctx.last_auto_epoch_state_path = auto_state_path
            ctx.last_auto_epoch_config_path = auto_config_path
            emit_event("auto_epoch_backup_written", {
                "state_path": str(auto_state_path),
                "config_path": str(auto_config_path),
                "epoch": ctx.start_epoch,
                "step": ctx.global_step,
            })

    # Signal handling: handle_interrupt comes from TrainingContext itself, bound
    # cross-platform in two ways (ADR §`runtime/training/phases/resume.py`):
    #   POSIX: SIGINT (CLI Ctrl+C / supervisor `os.kill(pid, SIGINT)`)
    #   Windows: SIGINT is left for CLI Ctrl+C; SIGBREAK catches the supervisor's
    #     CTRL_BREAK_EVENT (a CREATE_NEW_PROCESS_GROUP child process group doesn't
    #     receive CTRL_C_EVENT)
    signal.signal(signal.SIGINT, ctx.handle_interrupt)
    if os.name == "nt":
        # SIGBREAK doesn't exist on POSIX; only register it on Windows
        signal.signal(signal.SIGBREAK, ctx.handle_interrupt)  # type: ignore[attr-defined]

    ctx.current_epoch = ctx.start_epoch
    ctx.model.train()
    # Schedule-Free-family optimizers (PPSF / soap_sf etc.) must start in
    # train_mode: their parameter tensors hold the gradient evaluation point y,
    # not the averaged x. We duck-type rather than hardcode optimizer_type, so
    # new schedule-free variants need zero changes here; AdamW / Prodigy have no
    # .train method and are silently skipped via hasattr.
    if hasattr(ctx.optimizer, "train") and callable(getattr(ctx.optimizer, "train")):
        ctx.optimizer.train()
    # step_start_time is reset inside train_loop itself; not needed here

    # Set up the sample prompt list (supports multi-character rotation)
    ctx.sample_prompts = getattr(args, "sample_prompts", []) or []
    if not ctx.sample_prompts and args.sample_prompt:
        ctx.sample_prompts = [args.sample_prompt]
    ctx.sample_prompt_idx = 0
    if bool(getattr(args, "edit_mode", False)):
        # Edit training without preview prompts: redo the first examples (their
        # input images + their text), so previews show whether "after" comes out.
        # A pause snapshot stores these example texts as sample_prompts; on resume
        # they come back as args, so matching texts re-tie them to their inputs
        # (otherwise previews rotate one text over the first example's input).
        picks = _edit_preview_examples(ctx, limit=3)
        captions = [caption for caption, _ in picks]
        if picks and (not ctx.sample_prompts or list(ctx.sample_prompts) == captions):
            ctx.sample_prompts = captions
            ctx.sample_refs = [refs for _, refs in picks]
            ctx.emit(f"Edit previews: {len(picks)} training example(s) redone at each sample")

    # Step 0 initial sampling (baseline result, tests all prompts)
    # Only runs for a fresh training run (global_step == 0); skipped on resume
    sampling_enabled = args.sample_steps > 0 or args.sample_every > 0
    if ctx.global_step == 0 and sampling_enabled:
        ctx.emit("Sampling (step 0, baseline)...")
        # one preview-base swap (Krea2 Turbo) for all baseline prompts
        with preview_base_scope(ctx) as ready:
            for i, prompt in enumerate(ctx.sample_prompts[:3] if ready else []):  # test at most 3
                ctx.current_sample_refs = ctx.sample_refs[i] if ctx.sample_refs else None
                sample_path = ctx.sample_dir / f"step_0_baseline_{i}.png"
                run_sample(
                    ctx,
                    prompt=prompt,
                    sample_path=sample_path,
                    wandb_key="samples/baseline",
                    wandb_caption=f"step 0 baseline {i}: {prompt}",
                    wandb_step=0,
                    seed_offset=i,
                )
    elif ctx.global_step > 0 and sampling_enabled:
        ctx.emit(f"Skipping startup baseline sampling (resumed from step {ctx.global_step}, not step 0)")

    # ADR §8.1 is_pausable signal: once the resume phase finishes -> training
    # enters the main loop -> the user may pause. When the supervisor's
    # `_on_line` receives this event it sets slot.train_loop_started = True,
    # which dispatches is_pausable=True over SSE to unlock the UI's pause button.
    emit_event("train_loop_started", {"global_step": ctx.global_step})
