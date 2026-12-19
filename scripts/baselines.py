"""Compress a fine-tune with existing lossless tools to create a baseline for residual.

Each tool runs on one tensor at a time. Sizes count tensor bytes only, not the header.
Every result is decompressed and checked against the original.

  zstd -3, -19   general-purpose compressor, without the base
  ZipNN          splits off the exponent byte and codes it, without the base
  ZipNN delta    ZipNN against the base tensor
  BitX           XOR with the base, then zstd on the exponent bytes and on the
                 sign+mantissa bytes (official ZipLLM code)

The tools that use the base skip tensors that are bit-identical to it.

usage: uv run --group baselines python scripts/baselines.py BASE_DIR FT_DIR [BITX_BINARY]

BITX_BINARY is the bitx example from ZipLLM, built with `cargo build --release --example bitx`.
Without it, BitX is skipped.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import zstandard
from zipnn import ZipNN

from residual.safetensors_header import read_bits, read_model


def zstd_size(data: bytes, level: int) -> int:
    compressed = zstandard.ZstdCompressor(level=level, threads=-1).compress(data)
    if zstandard.ZstdDecompressor().decompress(compressed) != data:
        raise RuntimeError(f"zstd -{level}: round trip failed")
    return len(compressed)


def zipnn_size(data: bytes) -> int:
    # ZipNN decodes wrongly when given immutable bytes, and correctly when given a bytearray.
    codec = ZipNN(bytearray_dtype="bfloat16")
    compressed = codec.compress(bytearray(data))
    if bytes(codec.decompress(compressed)) != data:
        raise RuntimeError("ZipNN: round trip failed")
    return len(compressed)


def zipnn_delta_size(base: bytes, ft: bytes) -> int:
    codec = ZipNN(bytearray_dtype="bfloat16", delta_compressed_type="byte")
    compressed = codec.compress(bytearray(ft), delta_second_data=bytearray(base))
    restored = codec.decompress(compressed, delta_second_data=bytearray(base))
    if bytes(restored) != ft:
        raise RuntimeError("ZipNN delta: round trip failed")
    return len(compressed)


def bitx_size(bitx_binary: str, base: np.ndarray, ft: np.ndarray, work_dir: Path) -> int:
    """Run the BitX binary on one tensor pair, then rebuild the fine-tune from its output."""
    base_file, ft_file = work_dir / "base", work_dir / "ft"
    exp_file, sign_mantissa_file = work_dir / "exp", work_dir / "sign_mantissa"
    base_file.write_bytes(base.tobytes())
    ft_file.write_bytes(ft.tobytes())
    subprocess.run(
        [
            bitx_binary,
            base_file,
            ft_file,
            "--compress",
            "--compressed-exp",
            exp_file,
            "--compressed-sm",
            sign_mantissa_file,
        ],
        check=True,
        capture_output=True,
    )
    exp_compressed = exp_file.read_bytes()
    sign_mantissa_compressed = sign_mantissa_file.read_bytes()

    # The streams do not store their length, so pass the expected one: one byte per weight.
    decompressor = zstandard.ZstdDecompressor()
    exp = decompressor.decompress(exp_compressed, max_output_size=ft.size)
    sign_mantissa = decompressor.decompress(sign_mantissa_compressed, max_output_size=ft.size)
    exp = np.frombuffer(exp, np.uint8).astype(np.uint16)
    sign_mantissa = np.frombuffer(sign_mantissa, np.uint8).astype(np.uint16)

    # Put the 16-bit XOR back together: sign | exponent | mantissa.
    xor = ((sign_mantissa >> 7) << 15) | (exp << 7) | (sign_mantissa & 0x7F)
    if not np.array_equal(base ^ xor, ft):
        raise RuntimeError("BitX: round trip failed")

    # ZipLLM stores an 8-byte length in front of the two streams.
    return 8 + len(exp_compressed) + len(sign_mantissa_compressed)


def main(base_dir: str, ft_dir: str, bitx_binary: str | None = None) -> None:
    base, ft = read_model(Path(base_dir)), read_model(Path(ft_dir))
    shared = [
        name
        for name in base
        if name in ft
        and base[name].shape == ft[name].shape
        and base[name].dtype == ft[name].dtype == "BF16"
    ]
    skipped = sorted((base.keys() | ft.keys()) - set(shared))

    tools = ["zstd -3", "zstd -19", "ZipNN", "ZipNN delta"] + (["BitX"] if bitx_binary else [])
    compressed_bytes = dict.fromkeys(tools, 0)
    total_bytes = 0
    unchanged_tensors = 0

    with tempfile.TemporaryDirectory() as work_dir:
        for i, name in enumerate(shared, 1):
            print(f"\r  {i}/{len(shared)} tensors", end="", file=sys.stderr)
            base_bits, ft_bits = read_bits(base[name]), read_bits(ft[name])
            ft_bytes = ft_bits.tobytes()
            total_bytes += len(ft_bytes)

            compressed_bytes["zstd -3"] += zstd_size(ft_bytes, 3)
            compressed_bytes["zstd -19"] += zstd_size(ft_bytes, 19)
            compressed_bytes["ZipNN"] += zipnn_size(ft_bytes)

            if np.array_equal(base_bits, ft_bits):
                unchanged_tensors += 1
                continue
            compressed_bytes["ZipNN delta"] += zipnn_delta_size(base_bits.tobytes(), ft_bytes)
            if bitx_binary:
                compressed_bytes["BitX"] += bitx_size(
                    bitx_binary, base_bits, ft_bits, Path(work_dir)
                )
    print(file=sys.stderr)

    print(f"compared:    {len(shared)} tensors, {total_bytes:,} bytes (BF16, same name and shape)")
    print(f"skipped:     {len(skipped)} tensors" + (f": {', '.join(skipped)}" if skipped else ""))
    print(f"unchanged:   {unchanged_tensors} tensors, skipped by the tools that use the base")
    print("\nAll results decompressed and checked bit for bit.")

    print(f"\n  {'tool':12s}  {'uses base':>9s}  {'compressed bytes':>16s}  {'ratio':>7s}")
    for tool in tools:
        size = compressed_bytes[tool]
        print(
            f"  {tool:12s}  {'yes' if tool in ('ZipNN delta', 'BitX') else 'no':>9s}"
            f"  {size:16,}  {total_bytes / size:6.2f}x"
        )


if __name__ == "__main__":
    main(*sys.argv[1:4])
