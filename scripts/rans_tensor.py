"""Code one tensor's ULP distances with rANS, one table per base exponent, and compare with H.

Every table entry has to be stored, and most d values are rare. So only d with |d| <= K get
their own symbol. Every other d becomes one escape symbol, and that weight's fine-tuned 16 bits
are stored raw. A larger K means fewer escapes but bigger tables, so several K are tried.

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

# constriction is compiled and ships no type stubs, so type checkers can't see its classes.
Categorical: Any = constriction.stream.model.Categorical  # type: ignore[attr-defined]
AnsCoder: Any = constriction.stream.stack.AnsCoder  # type: ignore[attr-defined]


def ideal_bits(counts: np.ndarray) -> float:
    """Total bits to code these counts at their own entropy: sum of c * log2(N / c)."""
    nonzero = counts[counts > 0].astype(np.float64)
    return float((nonzero * np.log2(nonzero.sum() / nonzero)).sum())


def model(counts: np.ndarray) -> Any:
    return Categorical((counts / counts.sum()).astype(np.float32), perfect=False)


def code(base_bits: np.ndarray, ft_bits: np.ndarray, limit: int) -> dict[str, float]:
    """Encode with an escape for |d| > limit, decode, and check the round trip.

    Returns the number of escaped weights and the sizes in bits.
    """
    dist = ordered(ft_bits) - ordered(base_bits)
    exps = exponent(base_bits)
    escape = 2 * limit + 1
    symbols = np.where(np.abs(dist) <= limit, dist + limit, escape).astype(np.int32)

    # One table per exponent. The decoder knows each weight's exponent from the base.
    rows = np.unique(exps)
    tables = {e: np.bincount(symbols[exps == e], minlength=escape + 1) for e in rows}

    # rANS is a stack: encode the rows backwards so they decode in order.
    encoder = AnsCoder()
    for e in rows[::-1]:
        encoder.encode_reverse(symbols[exps == e], model(tables[e]))
    compressed = encoder.get_compressed()
    escaped = ft_bits[symbols == escape]

    decoder = AnsCoder(compressed)
    decoded = np.empty_like(symbols)
    for e in rows:
        in_row = exps == e
        decoded[in_row] = decoder.decode(model(tables[e]), int(in_row.sum()))
    rebuilt = unordered(ordered(base_bits) + decoded - limit)
    rebuilt[decoded == escape] = escaped
    if not np.array_equal(rebuilt, ft_bits):
        raise RuntimeError(f"K={limit}: round trip failed")

    return {
        "escaped": float(escaped.size),
        "payload": compressed.nbytes * 8,
        "ideal payload": sum(ideal_bits(t) for t in tables.values()),
        "raw escapes": escaped.nbytes * 8,
        "tables": len(rows) * (escape + 1) * 32,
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

    print("\n  bits/weight, every result decoded and checked bit for bit")
    print(
        f"  {'K':>5s} {'escaped':>8s} {'rANS':>7s} {'its H':>7s}"
        f" {'escapes':>8s} {'tables':>7s} {'total':>7s} {'ratio':>7s}"
    )
    for limit in LIMITS:
        size = code(base_bits, ft_bits, limit)
        total = size["payload"] + size["raw escapes"] + size["tables"]
        print(
            f"  {limit:5d} {size['escaped'] / weights:8.3%}"
            f" {size['payload'] / weights:7.3f} {size['ideal payload'] / weights:7.3f}"
            f" {size['raw escapes'] / weights:8.3f} {size['tables'] / weights:7.3f}"
            f" {total / weights:7.3f} {16 * weights / total:6.2f}x"
        )


if __name__ == "__main__":
    main(*sys.argv[1:4])
