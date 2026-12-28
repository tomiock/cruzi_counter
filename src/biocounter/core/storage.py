"""Lossless serialization helpers for generic result data."""

from __future__ import annotations

import base64
import zlib
from typing import Any

import numpy as np

from .errors import InputError


def _put_varint(value: int, out: bytearray) -> None:
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def _read_varint(raw: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if pos >= len(raw):
            raise InputError("Truncated label_map RLE payload")
        byte = raw[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7


def _zigzag_encode(value: int) -> int:
    return (value << 1) if value >= 0 else ((-value << 1) - 1)


def _zigzag_decode(value: int) -> int:
    return (value >> 1) if not (value & 1) else -((value + 1) >> 1)


def pack_label_map(labels: np.ndarray) -> dict[str, Any]:
    """Encode a 2D integer label map as deterministic RLE + zlib + base64."""
    arr = np.asarray(labels, dtype=np.int32)
    if arr.ndim != 2:
        raise InputError(f"labels must be 2D, got shape {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    flat = arr.ravel()
    if flat.size == 0:
        values = np.zeros(0, dtype=np.int32)
        lengths = np.zeros(0, dtype=np.int64)
    else:
        changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [flat.size]))
        values = flat[starts]
        lengths = ends - starts
    out = bytearray()
    _put_varint(len(values), out)
    for value in values.tolist():
        _put_varint(_zigzag_encode(int(value)), out)
    for length in lengths.tolist():
        _put_varint(int(length), out)
    data = base64.b64encode(zlib.compress(bytes(out), 9)).decode("ascii")
    return {"shape": [h, w], "encoding": "rle-zlib-b64", "data": data}


def unpack_label_map(payload: dict[str, Any]) -> np.ndarray:
    """Decode a label_map produced by :func:`pack_label_map`."""
    if not isinstance(payload, dict):
        raise InputError("label_map must be a JSON object")
    shape = payload.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise InputError("label_map.shape must be [height, width]")
    try:
        h, w = int(shape[0]), int(shape[1])
    except (TypeError, ValueError) as exc:
        raise InputError("label_map.shape must be [height, width]") from exc
    if h < 0 or w < 0:
        raise InputError("label_map.shape cannot be negative")
    try:
        raw = zlib.decompress(base64.b64decode(str(payload.get("data", ""))))
        pos = 0
        n_runs, pos = _read_varint(raw, pos)
        values = np.empty(n_runs, dtype=np.int32)
        lengths = np.empty(n_runs, dtype=np.int64)
        for idx in range(n_runs):
            encoded, pos = _read_varint(raw, pos)
            values[idx] = _zigzag_decode(encoded)
        for idx in range(n_runs):
            length, pos = _read_varint(raw, pos)
            lengths[idx] = length
        if pos != len(raw):
            raise InputError("Trailing bytes in label_map RLE payload")
        total = int(lengths.sum()) if n_runs else 0
        if total != h * w:
            raise InputError(
                f"label_map RLE total {total} does not match shape ({h}, {w})"
            )
        flat = np.repeat(values, lengths) if n_runs else np.zeros(0, dtype=np.int32)
        return flat.reshape((h, w)).astype(np.int32, copy=False)
    except InputError:
        raise
    except Exception as exc:
        raise InputError(f"Invalid label_map payload: {exc}") from exc
