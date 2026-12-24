"""What takes space in studio_data, and what of it can be deleted safely.

One walk over studio_data sorts every file into a kind (shown as a bar in Settings) and collects
the files of each cleanup group:

- ``old_states``    archive copies of a training state (``training_state_*.pt``) except the newest
                    one of each run. Resuming a paused / failed run doesn't use them: it continues
                    from the automatic recovery point in ``tasks/<id>/state``.
- ``finished``      automatic recovery points of finished runs. Only "Extend" needs them.
- ``caches``        VAE latents and caption encodings; the next training computes them again.
- ``thumbs``        image thumbnails, made again when a page shows them.
- ``pip``           packages kept by the installer (``<repo>/.cache/pip``).

Never offered: LoRA files, images, captions, configs, samples, logs. Files of a running or queued
task and every path the queue still refers to are left out.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .. import db
from ..infrastructure.paths import REPO_ROOT, STUDIO_DATA

logger = logging.getLogger(__name__)

KINDS = ("loras", "states", "images", "caches", "thumbs", "other")
GROUPS = ("old_states", "finished", "caches", "thumbs", "pip")

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".jxl", ".gif", ".avif", ".bmp"}
_ACTIVE = {"running", "pending", "scheduled"}
_FINISHED = {"done", "canceled", "failed"}
_TASK_DIR = re.compile(r"^task_(\d+)$")


@dataclass
class Group:
    files: list[Path] = field(default_factory=list)
    bytes: int = 0

    def add(self, path: Path, size: int) -> None:
        self.files.append(path)
        self.bytes += size


@dataclass
class Scan:
    kinds: dict[str, int]
    groups: dict[str, Group]


def _walk(root: Path) -> Iterator[tuple[Path, int, float]]:
    """(file, size, mtime) of everything below ``root``; links are not followed."""
    stack = [root]
    while stack:
        try:
            entries = list(os.scandir(stack.pop()))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_symlink() or entry.is_junction():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                else:
                    info = entry.stat(follow_symlinks=False)
                    yield Path(entry.path), info.st_size, info.st_mtime
            except OSError:
                continue


def _tasks() -> tuple[dict[int, str], set[str]]:
    """(task id -> status, state files a task that can still continue refers to)."""
    with db.connection_for() as conn:
        rows = conn.execute("SELECT id, status, paused_state_path, last_state_path FROM tasks").fetchall()
    statuses = {int(r["id"]): str(r["status"]) for r in rows}
    kept: set[str] = set()
    for r in rows:
        if r["status"] not in _FINISHED:
            kept.update(os.path.normcase(str(p)) for p in (r["paused_state_path"], r["last_state_path"]) if p)
    return statuses, kept


def _is_cache(parts: tuple[str, ...], name: str) -> bool:
    if parts[0] == "datasets":
        return len(parts) > 2 and parts[2] == "cache"
    if parts[0] == "tasks":
        return len(parts) > 2 and parts[2] == ".text-cache"
    if parts[0] == "projects":
        in_set = any(p in ("train", "reg", "validation") for p in parts[3:5])
        return in_set and (name.endswith(".npz") or name.endswith(".text.safetensors"))
    return False


def scan(root: Path | None = None) -> Scan:
    base = root or STUDIO_DATA
    statuses, kept = _tasks()
    busy = any(s in _ACTIVE for s in statuses.values())
    kinds: dict[str, int] = dict.fromkeys(KINDS, 0)
    groups = {name: Group() for name in GROUPS}
    archives: dict[Path, list[tuple[float, Path, int]]] = defaultdict(list)

    for path, size, mtime in _walk(base):
        parts = path.relative_to(base).parts
        name = path.name.lower()
        if parts[0] == "thumb_cache":
            kinds["thumbs"] += size
            groups["thumbs"].add(path, size)
        elif _is_cache(parts, name):
            kinds["caches"] += size
            if not busy:
                groups["caches"].add(path, size)
        elif name.endswith(".pt"):
            kinds["states"] += size
            if name.startswith("training_state_"):
                archives[path.parent].append((mtime, path, size))
            elif parts[0] == "tasks" and len(parts) > 2 and parts[2] == "state" and parts[1].isdigit():
                if statuses.get(int(parts[1]), "done") in _FINISHED and os.path.normcase(str(path)) not in kept:
                    groups["finished"].add(path, size)
        elif name.endswith(".safetensors"):
            kinds["loras"] += size
        elif path.suffix.lower() in _IMAGE_EXTS:
            kinds["images"] += size
        else:
            kinds["other"] += size

    for folder, items in archives.items():
        match = _TASK_DIR.match(folder.name)
        if match and statuses.get(int(match.group(1))) in _ACTIVE or (not match and busy):
            continue
        items.sort(key=lambda item: item[0])
        for _mtime, path, size in items[:-1]:
            if os.path.normcase(str(path)) not in kept:
                groups["old_states"].add(path, size)

    for path, size, _mtime in _walk(REPO_ROOT / ".cache" / "pip"):
        groups["pip"].add(path, size)
    return Scan(kinds, groups)


def report() -> dict[str, Any]:
    result = scan()
    disk = shutil.disk_usage(STUDIO_DATA)
    return {
        "path": str(STUDIO_DATA),
        "total_bytes": sum(result.kinds.values()),
        "disk_free": disk.free,
        "disk_total": disk.total,
        "kinds": [{"key": k, "bytes": v} for k, v in result.kinds.items()],
        "groups": [{"key": k, "bytes": g.bytes, "files": len(g.files)} for k, g in result.groups.items()],
    }


def clean(keys: list[str]) -> dict[str, Any]:
    """Delete the files of the chosen groups. Scans again first, so nothing that became busy or
    referenced since the page was opened is touched."""
    result = scan()
    freed = deleted = failed = 0
    for key in dict.fromkeys(keys):
        for path in result.groups[key].files:
            try:
                size = path.stat().st_size
                path.unlink()
            except OSError as exc:  # in use right now, already gone
                logger.info("[disk] not deleted: %s (%s)", path, exc)
                failed += 1
                continue
            if path.suffix == ".pt":
                path.with_suffix(".config.json").unlink(missing_ok=True)
            freed += size
            deleted += 1
    logger.info("[disk] cleaned %s: %d files, %.2f GB", ", ".join(keys), deleted, freed / 1e9)
    return {"freed_bytes": freed, "deleted": deleted, "failed": failed}
