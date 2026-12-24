"""Writes the automatic recovery point next to training instead of in the middle of it.

A recovery point is around 1 GB and takes a SATA SSD 8-15 seconds; with a small dataset that
happens every minute or two. Copying the state to RAM takes a fraction of a second, so training
goes on while a thread writes the copy to disk.

What must follow a finished file (telling the supervisor there is a point to resume from) runs in
the training thread: ``poll()`` every step, ``wait()`` before the next write, on pause and at the
end. With too little free RAM for the copy the file is written in place, as before.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

import torch

logger = logging.getLogger(__name__)

#: RAM that stays free next to the copy
_RAM_RESERVE = 3 * 1024 ** 3


def _tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(map(_tensor_bytes, value.values()))
    if isinstance(value, (list, tuple)):
        return sum(map(_tensor_bytes, value))
    return 0


def _frozen_copy(value: Any) -> Any:
    """Own copy of the state: tensors in RAM, containers rebuilt (training keeps changing the originals)."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if type(value) in (dict,):
        return {key: _frozen_copy(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_frozen_copy(item) for item in value)
    if isinstance(value, dict):  # OrderedDict, defaultdict
        copied = value.copy()
        for key, item in value.items():
            copied[key] = _frozen_copy(item)
        return copied
    return value


class StateWriter:
    def __init__(self) -> None:
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None
        self._after: Optional[Callable[[], None]] = None

    def submit(self, state: dict, write: Callable[[dict], None], after: Callable[[], None]) -> None:
        """Write ``state`` with ``write(state)`` in the background, then ``after()`` in this thread."""
        from training.sysmem import available_ram_bytes

        self.wait()
        free = available_ram_bytes()
        if free is None or free < _tensor_bytes(state) + _RAM_RESERVE:
            write(state)
            after()
            return
        copy = _frozen_copy(state)

        def work() -> None:
            try:
                write(copy)
            except BaseException as exc:  # noqa: BLE001 -- reported by poll() / wait()
                self._error = exc

        self._error, self._after = None, after
        # Not a daemon: a crash of the training thread still lets the file finish
        self._thread = threading.Thread(target=work, name="recovery-point")
        self._thread.start()

    def poll(self) -> None:
        """Finish up if the file is done; returns at once."""
        if self._thread is not None and not self._thread.is_alive():
            self.wait()

    def wait(self) -> None:
        thread = self._thread
        if thread is None:
            return
        thread.join()
        self._thread = None
        after, self._after = self._after, None
        if self._error is not None:
            logger.warning("The recovery point could not be written, training goes on: %s", self._error)
            self._error = None
        elif after is not None:
            after()
