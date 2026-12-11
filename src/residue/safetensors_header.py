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
