"""Measure how far each weight moved from base to fine-tune, in BF16 steps (ULPs).

d is the number of BF16 steps from the base value to the fine-tuned value. d = 0 means the
bits are identical, d > 0 means the value went up, d < 0 means it went down. A weight that
changes sign gets a very large |d|, because it has to step through every value near zero.

With the base and d, the fine-tuned weight can be rebuilt exactly. If d is usually small,
it takes fewer bits to store than the 16-bit weight, so this shows how much storing d instead
would save. The breakdown by tensor type shows which tensors moved less.
"""

import re
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from residual.bf16 import BINS, SPAN, ordered
from residual.safetensors_header import read_bits, read_model

LAYER = re.compile(r"^model\.layers\.\d+\.")


def tensor_type(name: str) -> str:
    """Tensor name without the layer index.

    'model.layers.7.mlp.up_proj.weight' -> 'mlp.up_proj.weight'
    """
    return LAYER.sub("", name)


def histogram(base_bits: np.ndarray, ft_bits: np.ndarray) -> np.ndarray:
    """Count of each ULP distance d = ordered(ft) - ordered(base).

    Positive d means the value went up.
    """
    dist = ordered(ft_bits) - ordered(base_bits)
    # bincount needs indices from 0, so bin i holds d = i - (SPAN - 1).
    return np.bincount(dist + (SPAN - 1), minlength=BINS)


def magnitude(counts: np.ndarray) -> np.ndarray:
    """Fold a signed histogram into counts of |d|: entry k counts d = +k and d = -k."""
    up = counts[SPAN - 1 :]  # d = 0, 1, 2, ...
    down = np.r_[0, counts[SPAN - 2 :: -1]]  # d = -1, -2, ..., shifted so entry k is d = -k
    return up + down


def buckets(max_dist: int) -> Iterator[tuple[int, int]]:
    """Ranges of |d| that double in width: 0, 1, 2, 3-4, 5-8, 9-16, ..."""
    yield 0, 0
    low, high = 1, 1
    while low <= max_dist:
        yield low, high
        low, high = high + 1, high * 2


def median(mag_counts: np.ndarray) -> int:
    cum = np.cumsum(mag_counts)
    return int(np.searchsorted(cum, cum[-1] / 2))


def largest(mag_counts: np.ndarray) -> int:
    """The largest |d| that any weight has."""
    return int(np.flatnonzero(mag_counts)[-1])


def main(base_dir: str, ft_dir: str) -> None:
    base, ft = read_model(Path(base_dir)), read_model(Path(ft_dir))
    shared = [
        name
        for name in base
        if name in ft
        and base[name].shape == ft[name].shape
        and base[name].dtype == ft[name].dtype == "BF16"
    ]
    skipped = sorted((base.keys() | ft.keys()) - set(shared))

    counts_by_type: defaultdict[str, np.ndarray] = defaultdict(
        lambda: np.zeros(BINS, dtype=np.int64)
    )
    for name in shared:
        counts_by_type[tensor_type(name)] += histogram(read_bits(base[name]), read_bits(ft[name]))

    counts = sum(counts_by_type.values(), start=np.zeros(BINS, dtype=np.int64))
    mag_counts = magnitude(counts)
    total_weights = int(mag_counts.sum())
    max_dist = largest(mag_counts)

    print(f"compared:    {len(shared)} tensors (BF16, same name and shape)")
    print(f"skipped:     {len(skipped)} tensors" + (f": {', '.join(skipped)}" if skipped else ""))

    print("\nOverall, |d| = BF16 steps between the base and fine-tuned value:")
    print(f"  {'|d|':>11s}  {'weights':>13s}  {'share':>7s}  {'cumulative':>10s}")
    cum = 0
    for low, high in buckets(max_dist):
        weights = int(mag_counts[low : high + 1].sum())
        cum += weights
        label = str(low) if low == high else f"{low}-{high}"
        print(
            f"  {label:>11s}  {weights:13,}  {weights / total_weights:7.2%}"
            f"  {cum / total_weights:10.2%}"
        )

    changed = total_weights - int(mag_counts[0])
    went_up = int(counts[SPAN:].sum())
    print(f"\n  changed weights that went up:   {went_up / changed:.2%}")
    print(f"  changed weights that went down: {(changed - went_up) / changed:.2%}")
    print(f"  median |d|: {median(mag_counts)}    max |d|: {max_dist:,}")

    print("\nBy tensor type, most moved first:")
    cols = ["|d|=0", "|d|<=1", "|d|<=4", "|d|<=16", "median", "max"]
    print(f"  {'type':34s}" + "".join(f"{col:>9s}" for col in cols))
    rows = []
    for name, type_counts in counts_by_type.items():
        type_mag = magnitude(type_counts)
        type_total = type_mag.sum()
        shares = [type_mag[: limit + 1].sum() / type_total for limit in (0, 1, 4, 16)]
        rows.append((name, shares, median(type_mag), largest(type_mag)))

    # Sort by the share with |d| <= 1, so the types that moved most come first.
    for name, shares, type_median, type_max in sorted(rows, key=lambda row: row[1][1]):
        print(
            f"  {name:34s}"
            + "".join(f"{share:9.2%}" for share in shares)
            + f"{type_median:9d}{type_max:9,}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:3])
