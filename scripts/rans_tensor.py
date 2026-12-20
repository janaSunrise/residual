"""Code one tensor's ULP distances with rANS, one table per base exponent, and compare with H.

Every table entry has to be stored, and most d values are rare. So only d with |d| <= K get
their own symbol. Every other d is escaped, in one of two ways:

- raw: one escape symbol, then the weight's fine-tuned 16 bits stored raw.
- bucketed: a symbol for the sign of d, the bit length n of |d|, and the top t of the n - 1
  bits below its leading 1. The remaining bits are stored raw. There are at most
  2 * 16 * 2^t such symbols, since |d| < 2^16. Small |d| are more common even inside a bucket,
  so coding the top bits with rANS beats storing them raw, at the cost of bigger tables.

A larger K means fewer escapes but bigger tables, so several K are tried.

The tables are counts from the tensor itself, stored as 4 bytes each. Every result is decoded
and checked against the fine-tuned bits.
"""

import sys
from pathlib import Path
from typing import Any

import constriction
import numpy as np

from residual.bf16 import exponent, ordered, unordered
from residual.safetensors_header import read_bits, read_model

LIMITS = (4, 16, 64, 256, 1024)
TOP_BITS = (None, 0, 1, 2, 3)  # None stores escapes as 16 raw bits

# constriction is compiled and ships no type stubs, so type checkers can't see its classes.
Categorical: Any = constriction.stream.model.Categorical  # type: ignore[attr-defined]
AnsCoder: Any = constriction.stream.stack.AnsCoder  # type: ignore[attr-defined]


def ideal_bits(counts: np.ndarray) -> float:
    """Total bits to code these counts at their own entropy: sum of c * log2(N / c)."""
    nonzero = counts[counts > 0].astype(np.float64)
    return float((nonzero * np.log2(nonzero.sum() / nonzero)).sum())


def model(counts: np.ndarray) -> Any:
    return Categorical((counts / counts.sum()).astype(np.float32), perfect=False)


def bit_length(a: np.ndarray) -> np.ndarray:
    """Number of bits in each positive integer. frexp gives a = m * 2^n with 0.5 <= m < 1."""
    return np.frexp(a)[1]


def code(
    base_bits: np.ndarray, ft_bits: np.ndarray, limit: int, top: int | None
) -> dict[str, float]:
    """Encode with an escape for |d| > limit, decode, and check the round trip.

    top is the number of low bits coded in the escape symbol, or None for raw escapes.

    Returns the number of escaped weights and the sizes in bits.
    """
    dist = ordered(ft_bits) - ordered(base_bits)
    exps = exponent(base_bits)
    first_escape = 2 * limit + 1
    symbols = (dist + limit).astype(np.int32)
    is_escape = np.abs(dist) > limit

    if top is not None:
        # The smallest bucket an escape can fall in. It also holds some |d| <= limit,
        # which never use it, so its low bits are slightly wasted.
        smallest = int(bit_length(np.array([limit + 1]))[0])
        size = np.abs(dist[is_escape])
        length = bit_length(size)
        coded = np.minimum(top, length - 1)  # a small bucket may have fewer than top low bits
        rest_width = length - 1 - coded
        low = size - (1 << (length - 1))
        rest = low & ((1 << rest_width) - 1)  # stored raw, rest_width bits each
        bucket = 2 * (length - smallest) + (dist[is_escape] < 0)
        symbols[is_escape] = first_escape + (bucket << top) + (low >> rest_width)
        alphabet = first_escape + (2 * (16 - smallest + 1) << top)
        raw_bits = int(rest_width.sum())
    else:
        symbols[is_escape] = first_escape
        escaped = ft_bits[is_escape]
        alphabet = first_escape + 1
        raw_bits = escaped.nbytes * 8

    # One table per exponent. The decoder knows each weight's exponent from the base.
    rows = np.unique(exps)
    tables = {e: np.bincount(symbols[exps == e], minlength=alphabet) for e in rows}

    # rANS is a stack: encode the rows backwards so they decode in order.
    encoder = AnsCoder()
    for e in rows[::-1]:
        encoder.encode_reverse(symbols[exps == e], model(tables[e]))
    compressed = encoder.get_compressed()

    decoder = AnsCoder(compressed)
    decoded = np.empty_like(symbols)
    for e in rows:
        in_row = exps == e
        decoded[in_row] = decoder.decode(model(tables[e]), int(in_row.sum()))
    was_escape = decoded >= first_escape
    if top is not None:
        index = decoded[was_escape] - first_escape
        bucket, high = index >> top, index & ((1 << top) - 1)
        length = smallest + bucket // 2
        rest_width = length - 1 - np.minimum(top, length - 1)
        size = (1 << (length - 1)) + (high << rest_width) + rest
        decoded_dist = decoded - limit
        decoded_dist[was_escape] = np.where(bucket % 2 == 1, -size, size)
        rebuilt = unordered(ordered(base_bits) + decoded_dist)
    else:
        rebuilt = unordered(ordered(base_bits) + decoded - limit)
        rebuilt[was_escape] = escaped
    if not np.array_equal(rebuilt, ft_bits):
        raise RuntimeError(f"K={limit}: round trip failed")

    return {
        "escaped": float(is_escape.sum()),
        "payload": compressed.nbytes * 8,
        "ideal payload": sum(ideal_bits(t) for t in tables.values()),
        "raw escapes": raw_bits,
        "tables": len(rows) * alphabet * 32,
    }


def main(base_dir: str, ft_dir: str, name: str) -> None:
    base_bits = read_bits(read_model(Path(base_dir))[name])
    ft_bits = read_bits(read_model(Path(ft_dir))[name])
    weights = base_bits.size

    # An unchanged tensor is copied from the base, so there is nothing to code.
    if np.array_equal(base_bits, ft_bits):
        print(f"tensor:   {name} is unchanged, nothing to code")
        return

    # The bound from entropy.py for this tensor: H(ULP | exp), tables not counted.
    dist = ordered(ft_bits) - ordered(base_bits)
    exps = exponent(base_bits)
    bound = sum(
        ideal_bits(np.unique(dist[exps == e], return_counts=True)[1]) for e in np.unique(exps)
    )

    print(f"tensor:   {name}, {weights:,} weights")
    print(
        f"bound:    H(ULP | exp) = {bound / weights:.3f} bits/weight,"
        f" best ratio {16 * weights / bound:.2f}x"
    )

    for top in TOP_BITS:
        how = "16 raw bits" if top is None else f"bucket symbol with top {top} low bits, rest raw"
        print(f"\n  escapes as {how}; bits/weight, every result decoded and checked bit for bit")
        print(
            f"  {'K':>5s} {'escaped':>8s} {'rANS':>7s} {'its H':>7s}"
            f" {'escapes':>8s} {'tables':>7s} {'total':>7s} {'ratio':>7s}"
        )
        for limit in LIMITS:
            size = code(base_bits, ft_bits, limit, top)
            total = size["payload"] + size["raw escapes"] + size["tables"]
            print(
                f"  {limit:5d} {size['escaped'] / weights:8.3%}"
                f" {size['payload'] / weights:7.3f} {size['ideal payload'] / weights:7.3f}"
                f" {size['raw escapes'] / weights:8.3f} {size['tables'] / weights:7.3f}"
                f" {total / weights:7.3f} {16 * weights / total:6.2f}x"
            )


if __name__ == "__main__":
    main(*sys.argv[1:4])
