"""Reading OpenFOAM ``boundaryData`` vector fields (the sampled LES planes).

Two formats are detected automatically.  Binary (``surfaceFormat boundaryData;
format binary``) is a ``FoamFile`` header followed by a raw little-endian
payload::

    FoamFile { version 2.0; format binary; arch "LSB;label=32;scalar=64"; ... }
    // * * * ... * * * //

    44226
    (<44226*3*8 raw bytes>)

``scalar=64`` in ``arch`` sets the payload width: a solver built in single
precision writes 32-bit values, and assuming float64 would silently return
garbage.

ASCII may come without a ``FoamFile`` header (the bare list format)::

    19481
    (
    (2.00078818 0.00110061079 0.0738238318)
    ...
    )

It is parsed by stripping the parentheses with ``bytes.translate`` and handing
the body to numpy, which is orders of magnitude faster than parsing line by
line.  Writing is done by :mod:`inflowmatch.inlet`.
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import numpy as np

__all__ = [
    "read_vector_field",
    "list_time_dirs",
]

# Parentheses are the only non-numeric characters inside the body of the list.
_PAREN_STRIP = bytes.maketrans(b"()", b"  ")

#: Last line of a ``FoamFile`` header block.
_HEADER_END = b"// * * *"

#: ``<count> (`` -- opens the list in both the ASCII and the binary format.
_COUNT_OPEN = re.compile(rb"(\d+)\s*\(")


def _split_header(raw: bytes) -> tuple[str, int]:
    """Split a ``FoamFile`` header off the front, returning ``(header, offset)``.

    Bare lists (the original dataset) have no header; they get ``("", 0)`` and
    the rest of the reader is unchanged for them.
    """
    if b"FoamFile" not in raw[:4096]:
        return "", 0
    i = raw.find(_HEADER_END)
    if i < 0:
        raise ValueError("FoamFile header is present but its terminator line is not")
    return raw[:i].decode("ascii", "replace"), raw.find(b"\n", i) + 1


def _payload_dtype(header: str) -> np.dtype | None:
    """Binary element dtype from the header, or ``None`` when the file is ASCII."""
    if not re.search(r"format\s+binary\s*;", header):
        return None
    arch = re.search(r'arch\s+"([^"]*)"', header)
    scalar = int(re.search(r"scalar=(\d+)", arch.group(1)).group(1)) if (
        arch and re.search(r"scalar=(\d+)", arch.group(1))) else 64
    if scalar not in (32, 64):
        raise ValueError(f"unsupported scalar width {scalar} in arch string")
    byteorder = "<" if (not arch or "MSB" not in arch.group(1)) else ">"
    return np.dtype(f"{byteorder}f{scalar // 8}")


def _parse_floats(body: bytes) -> np.ndarray:
    """Turn the raw body of an OpenFOAM list into a flat float64 array."""
    flat = body.translate(_PAREN_STRIP)
    with warnings.catch_warnings():
        # np.fromstring is deprecated for text but remains by far the fastest
        # option in numpy; the documented replacement (np.loadtxt) is ~50x slower.
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            return np.fromstring(flat, dtype=np.float64, sep=" ")
        except Exception:
            return np.array(flat.split(), dtype=np.float64)


def read_vector_field(path: str | os.PathLike, dtype=np.float32) -> np.ndarray:
    """Read an OpenFOAM ``boundaryData`` vector file into an ``(N, 3)`` array.

    Works for both the ``points`` file and the per-time ``U`` files, which share
    the same format.  Values are returned in the file's own (unstructured)
    ordering -- use :class:`inflowmatch.grid.Grid` to reorder them onto the tensor grid.
    """
    raw = Path(path).read_bytes()
    header, body_off = _split_header(raw)

    match = _COUNT_OPEN.search(raw, body_off)
    if match is None:
        raise ValueError(f"{path}: no '<count> (' list opening found")
    declared = int(match.group(1))
    open_idx = match.end()              # first byte after the opening bracket

    elem = _payload_dtype(header)
    if elem is not None:
        nbytes = 3 * declared * elem.itemsize
        chunk = raw[open_idx:open_idx + nbytes]
        if len(chunk) != nbytes:
            raise ValueError(
                f"{path}: binary payload truncated -- {len(chunk)} of {nbytes} bytes"
            )
        # The closing bracket must land exactly here.  If it does not, the
        # declared width is wrong and every value after the first is garbage.
        if raw[open_idx + nbytes:open_idx + nbytes + 1] != b")":
            raise ValueError(
                f"{path}: no ')' after {declared} x 3 x {elem.itemsize}-byte "
                f"values -- the arch scalar width is probably wrong"
            )
        values = np.frombuffer(chunk, dtype=elem)
    else:
        values = _parse_floats(raw[open_idx:raw.rindex(b")")])

    if values.size != 3 * declared:
        raise ValueError(
            f"{path}: header declares {declared} vectors "
            f"({3 * declared} floats) but {values.size} floats were parsed"
        )
    return values.reshape(declared, 3).astype(dtype, copy=False)


def list_time_dirs(patch_dir: str | os.PathLike) -> list[tuple[float, Path]]:
    """List the time directories of a ``boundaryData`` patch, sorted by time.

    Returns ``(time_value, path)`` pairs.  Non-numeric entries (such as the
    shared ``points`` file) are ignored.
    """
    patch_dir = Path(patch_dir)
    out: list[tuple[float, Path]] = []
    for entry in patch_dir.iterdir():
        if not entry.is_dir():
            continue
        try:
            out.append((float(entry.name), entry))
        except ValueError:
            continue        # not a time directory
    out.sort(key=lambda pair: pair[0])
    return out
