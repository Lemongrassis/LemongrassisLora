"""Fast reading of ``.safetensors`` weights.

``safetensors.safe_open`` maps the file into memory and lets the system page it in piece by
piece. On Windows that reads a SATA SSD at about 160 MB/s; asking for the same bytes in large
reads gives about 360 MB/s, and weights still in the file cache come back at memory speed.

``open_weights`` has the part of the ``safe_open`` interface the loaders use (``keys``,
``get_tensor``, ``get_slice``, ``metadata``), so it can replace it as is. A tensor type this
module doesn't know goes through ``safe_open``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

#: One read request. Large enough for full disk speed, small enough to stay interruptible.
_CHUNK = 16 * 1024 * 1024

_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
    "BOOL": torch.bool,
}


class open_weights:  # noqa: N801 -- used like the function it replaces
    def __init__(self, path: str | Path, framework: str = "pt", device: str = "cpu") -> None:
        del framework
        self.path = str(path)
        self.device = device
        self._file = open(self.path, "rb", buffering=0)
        try:
            size = os.fstat(self._file.fileno()).st_size
            length = int.from_bytes(self._file.read(8), "little")
            if not 0 < length <= min(size - 8, 100 * 1024 * 1024):
                raise ValueError(f"not a safetensors file: {self.path}")
            header = json.loads(self._read_exact(8, length))
            self._meta = header.pop("__metadata__", None)
            self._entries: dict[str, Any] = header
            self._data = 8 + length
            end = max((entry["data_offsets"][1] for entry in header.values()), default=0)
            if self._data + end > size:
                raise ValueError(f"the file is cut off, download it again: {self.path}")
        except BaseException:
            self._file.close()
            raise

    def __enter__(self) -> "open_weights":
        return self

    def __exit__(self, *exc: Any) -> None:
        self._file.close()

    def keys(self) -> list[str]:
        """Names in file order: reading them one after another never jumps around the disk."""
        return sorted(self._entries, key=lambda name: self._entries[name]["data_offsets"][0])

    def metadata(self) -> dict[str, str] | None:
        return self._meta

    def get_slice(self, name: str) -> "_Slice":
        return _Slice(self._entries[name])

    def get_tensor(self, name: str) -> torch.Tensor:
        entry = self._entries[name]
        dtype = _DTYPES.get(entry["dtype"])
        if dtype is None:
            from safetensors import safe_open

            with safe_open(self.path, framework="pt", device=str(self.device)) as handle:
                return handle.get_tensor(name)
        begin, end = entry["data_offsets"]
        raw = torch.empty(end - begin, dtype=torch.uint8)
        if raw.numel():
            self._read_into(self._data + begin, memoryview(raw.numpy()))
        tensor = raw.view(dtype).reshape(entry["shape"]) if raw.numel() else torch.empty(entry["shape"], dtype=dtype)
        return tensor if str(self.device) == "cpu" else tensor.to(self.device)

    def read_into(self, name: str, target: torch.Tensor) -> None:
        """``target.copy_(get_tensor(name))``, without the extra copy when the target allows it."""
        entry = self._entries[name]
        begin, end = entry["data_offsets"]
        if (target.device.type == "cpu" and target.is_contiguous() and end > begin
                and target.dtype == _DTYPES.get(entry["dtype"])
                and target.numel() * target.element_size() == end - begin):
            self._read_into(self._data + begin, memoryview(target.detach().reshape(-1).view(torch.uint8).numpy()))
        else:
            target.copy_(self.get_tensor(name).reshape(target.shape))

    # ------------------------------------------------------------------ internals
    def _read_exact(self, offset: int, count: int) -> bytes:
        buffer = bytearray(count)
        self._read_into(offset, memoryview(buffer))
        return bytes(buffer)

    def _read_into(self, offset: int, view: memoryview) -> None:
        self._file.seek(offset)
        done = 0
        while done < len(view):
            count = self._file.readinto(view[done:done + _CHUNK])
            if not count:
                raise EOFError(f"unexpected end of file: {self.path}")
            done += count


class _Slice:
    def __init__(self, entry: dict[str, Any]) -> None:
        self._entry = entry

    def get_dtype(self) -> str:
        return self._entry["dtype"]

    def get_shape(self) -> list[int]:
        return list(self._entry["shape"])
