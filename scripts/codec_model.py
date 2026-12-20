"""Code a fine-tune's changed tensors with residual.codec, decode them again and check every bit.

Each tensor is compared with H(d | exp), the best size for coding each ULP distance on its own
when only the base exponent is known. The codec can beat it because it predicts the update.

Usage: codec_model.py BASE_DIR FT_DIR [REGEX]
REGEX picks tensors by name, for example 'layers\\.(0|15)\\.'. Without it, every tensor is coded.
"""

import re
import sys
import time
from pathlib import Path

import numpy as np

from residual.bf16 import exponent, ordered
from residual.codec import decode, encode
from residual.safetensors_header import read_bits, read_model


def bound_bits(base_bits: np.ndarray, ft_bits: np.ndarray) -> float:
    """H(d | exp) in total bits: the entropy of the ULP distance given the base exponent."""
    dist = ordered(ft_bits) - ordered(base_bits)
    exps = exponent(base_bits)
    total = 0.0
    for exp in np.unique(exps):
        counts = np.unique(dist[exps == exp], return_counts=True)[1].astype(np.float64)
        total += float((counts * np.log2(counts.sum() / counts)).sum())
    return total


def main(base_dir: str, ft_dir: str, pattern: str = "") -> None:
    base_model = read_model(Path(base_dir))
    ft_model = read_model(Path(ft_dir))
    names = [name for name in base_model if re.search(pattern, name)]

    print(
        f"  {'tensor':48s} {'weights':>10s} {'rank':>4s} {'exact':>7s} {'bound':>6s} {'codec':>6s}"
        f" {'ratio':>7s} {'seconds':>7s}"
    )
    weights = coded = bound = 0.0
    unchanged = 0
    for name in names:
        info = base_model[name]
        base_bits = np.array(read_bits(info))
        ft_bits = np.array(read_bits(ft_model[name]))
        weights += base_bits.size
        # An unchanged tensor is copied from the base, so there is nothing to code.
        if np.array_equal(base_bits, ft_bits):
            unchanged += base_bits.size
            continue

        start = time.time()
        words, chosen = encode(base_bits, ft_bits, info.shape)
        if not np.array_equal(decode(base_bits, info.shape, words), ft_bits):
            raise RuntimeError(f"{name}: round trip failed")
        size = words.nbytes * 8
        tensor_bound = bound_bits(base_bits, ft_bits)
        coded += size
        bound += tensor_bound
        print(
            f"  {name:48s} {base_bits.size:10,d} {chosen['rank']:4d} {chosen['exact']:7.1%}"
            f" {tensor_bound / base_bits.size:6.3f} {size / base_bits.size:6.3f}"
            f" {16 * base_bits.size / size:6.2f}x {time.time() - start:7.1f}"
        )

    changed = weights - unchanged
    print(f"\nall {len(names)} tensors decoded and checked bit for bit")
    print(f"changed weights: {changed:,.0f} of {weights:,.0f}")
    print(
        f"bits/weight in changed tensors: bound {bound / changed:.3f}, codec {coded / changed:.3f}"
        f" ({16 * changed / coded:.2f}x)"
    )
    print(
        f"bits/weight over all {weights:,.0f} weights: codec {coded / weights:.3f}"
        f" ({16 * weights / coded:.2f}x)"
    )


if __name__ == "__main__":
    main(*sys.argv[1:4])
