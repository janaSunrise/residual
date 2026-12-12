"""Minimal safetensors header reader.

File layout:
    [8 bytes]  N, little-endian uint64: length of the JSON header
    [N bytes]  JSON: {name: {"dtype", "shape", "data_offsets": [begin, end]}, "__metadata__": {...}}
    [rest]     raw tensor bytes; offsets are relative to the start of this section
"""

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str  # e.g. "BF16", "F32"
    shape: tuple[int, ...]
    file: Path
    offset: int  # absolute byte offset in `file`
    nbytes: int


def read_header(path: Path) -> dict[str, TensorInfo]:
    with open(path, "rb") as f:
        # first 8 bytes = N, the JSON header length
        # "<Q": little-endian + uint64
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))

    data_start = 8 + n
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":  # no need for metadata
            continue

        begin, end = meta["data_offsets"]
        tensors[name] = TensorInfo(
            name=name,
            dtype=meta["dtype"],
            shape=tuple(meta["shape"]),
            file=path,
            offset=data_start + begin,
            nbytes=end - begin,
        )
    return tensors


def read_model(model_dir: Path) -> dict[str, TensorInfo]:
    """All tensors across every *.safetensors shard in a directory."""
    tensors: dict[str, TensorInfo] = {}
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        tensors.update(read_header(shard))
    return tensors


def read_bits(t: TensorInfo) -> np.ndarray:
    """Return the raw bit patterns of a BF16 tensor as a flat uint16 array.

    Each element is a weight's 16 bits as an integer: 1.0 (0 01111111 0000000) is 16256.
    numpy has no bfloat16 dtype, and bit-level operations (equality, XOR, ULP diff) only
    need the patterns anyway.

    The array is memory-mapped, not loaded. The OS reads pages from disk only as
    they are accessed, so even multi-GB tensors cost no RAM up front.
    """

    # Other dtypes differ in size or bit layout, so their bytes read as uint16 would be meaningless.
    if t.dtype != "BF16":
        raise ValueError(f"{t.name}: expected BF16, got {t.dtype}")

    # "<u2" = little-endian + unsigned 2-byte integer
    return np.memmap(
        t.file, dtype="<u2", mode="r", offset=t.offset, shape=(t.nbytes // 2,)
    )
