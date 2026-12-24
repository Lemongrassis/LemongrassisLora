"""Keeps Windows from slowing down or suspending a training process.

Training runs without a window of its own. Windows 11 may treat such a process as background
work and put it into its energy saving mode: lower CPU clocks, and on Intel's hybrid processors
(12th generation and later) only the efficiency cores. The GPU then waits for the CPU between
operations. A process can opt out of that, which is all ``request_full_speed`` does -- the
priority against other programs stays as it was.

``keep_awake`` holds off the sleep timer while training runs; the screen may still turn off.
Windows drops the request by itself when the process ends.

Does nothing on other systems, and a refused request never stops a run.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)

_PROCESS_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_EXECUTION_SPEED = 0x1
_IGNORE_TIMER_RESOLUTION = 0x4
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def request_full_speed() -> bool:
    """Opt this process out of Windows' power throttling."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class _PowerThrottling(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        process = kernel32.GetCurrentProcess()
        # A bit in ControlMask with its StateMask bit at 0 means: never throttle this.
        # Windows 10 doesn't know the timer bit and refuses the pair, hence the second try.
        for mask in (_EXECUTION_SPEED | _IGNORE_TIMER_RESOLUTION, _EXECUTION_SPEED):
            state = _PowerThrottling(1, mask, 0)
            if kernel32.SetProcessInformation(
                    process, _PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)):
                return True
    except Exception:  # noqa: BLE001 -- a convenience, never a reason to stop
        logger.debug("power throttling request failed", exc_info=True)
    return False


def keep_awake() -> bool:
    """No automatic sleep while the calling thread lives."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        set_state = ctypes.WinDLL("kernel32").SetThreadExecutionState
        set_state.argtypes, set_state.restype = [ctypes.c_uint], ctypes.c_uint
        return bool(set_state(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED))
    except Exception:  # noqa: BLE001
        logger.debug("keep-awake request failed", exc_info=True)
        return False
