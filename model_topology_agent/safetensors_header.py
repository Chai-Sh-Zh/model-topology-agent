"""Validate storage metadata without loading a tensor or executing repository code."""

from __future__ import annotations

import hashlib
import json
import math


MAX_HEADER_SIZE = 4_000_000
_WIDTH = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate safetensors key")
        result[key] = value
    return result


def _unsigned_list(value: object) -> bool:
    return isinstance(value, list) and all(type(v) is int and 0 <= v < 2**64 for v in value)


def parse_header(raw: bytes, file_size: int) -> dict:
    """Read only the JSON region. Offsets are relative to the subsequent tensor data."""
    if not raw.startswith(b"{") or len(raw) > MAX_HEADER_SIZE:
        raise ValueError("invalid safetensors header")
    tensors = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
    metadata = tensors.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError("invalid safetensors metadata")
    if not tensors:
        raise ValueError("empty safetensors header")

    intervals = []
    total_parameters = 0
    for tensor in tensors.values():
        if not isinstance(tensor, dict):
            raise ValueError("invalid safetensors tensor entry")
        dtype, shape, offsets = (tensor.get(k) for k in ("dtype", "shape", "data_offsets"))
        if not isinstance(dtype, str) or dtype not in _WIDTH:
            raise ValueError("unsupported safetensors dtype")
        if not _unsigned_list(shape) or len(shape) > 64:
            raise ValueError("invalid safetensors shape")
        if not _unsigned_list(offsets) or len(offsets) != 2:
            raise ValueError("invalid safetensors data_offsets")
        begin, end = offsets
        elements = math.prod(shape)
        if end - begin != elements * _WIDTH[dtype]:
            raise ValueError("safetensors tensor byte length disagrees with shape and dtype")
        intervals.append((begin, end))
        total_parameters += elements

    cursor = 0
    for begin, end in sorted(intervals):
        if begin != cursor:
            raise ValueError("safetensors data_offsets overlap or have gaps")
        cursor = end
    if 8 + len(raw) + cursor != file_size:
        raise ValueError("safetensors data_offsets disagree with file size")
    return {
        "index_file": "model.safetensors",
        "header_sha256": hashlib.sha256(raw).hexdigest(),
        "header_size": len(raw),
        "file_size": file_size,
        "tensor_count": len(tensors),
        "total_parameters": total_parameters,
        "tensors": tensors,
    }
