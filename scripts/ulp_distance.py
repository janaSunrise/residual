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
from pathlib import Path

import numpy as np

from residue.bf16 import BINS, SPAN, ordered
from residue.safetensors_header import read_bits, read_model

LAYER = re.compile(r"^model\.layers\.\d+\.")


def kind(name: str) -> str:
    """Tensor type without the layer index: 'model.layers.7.mlp.up_proj.weight' -> 'mlp.up_proj.weight'."""
    return LAYER.sub("", name)


def histogram(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Count of each ULP distance d = ordered(b) - ordered(a); positive d means the value went up."""
    d = ordered(b) - ordered(a)
    return np.bincount(d + (SPAN - 1), minlength=BINS)


def magnitude(h: np.ndarray) -> np.ndarray:
    """Fold a signed histogram into counts of |d|: entry k counts d = +k and d = -k."""
    up = h[SPAN - 1:]                         # d = 0, 1, 2, ...
    down = np.r_[0, h[SPAN - 2::-1]]          # d = -1, -2, ..., shifted so entry k is d = -k
    return up + down


def buckets(max_d: int):
    """Ranges of |d| that double in width: 0, 1, 2, 3-4, 5-8, 9-16, ..."""
    yield 0, 0
    lo, hi = 1, 1
    while lo <= max_d:
        yield lo, hi
        lo, hi = hi + 1, hi * 2


def median(mag: np.ndarray) -> int:
    c = np.cumsum(mag)
    return int(np.searchsorted(c, c[-1] / 2))


def main(base_dir: str, ft_dir: str) -> None:
    base, ft = read_model(Path(base_dir)), read_model(Path(ft_dir))
    shared = [
        n for n in base
        if n in ft
        and base[n].shape == ft[n].shape
        and base[n].dtype == ft[n].dtype == "BF16"
    ]
    skipped = sorted((base.keys() | ft.keys()) - set(shared))

    by_kind = defaultdict(lambda: np.zeros(BINS, dtype=np.int64))
    for name in shared:
        by_kind[kind(name)] += histogram(read_bits(base[name]), read_bits(ft[name]))

    h = sum(by_kind.values())
    mag = magnitude(h)
    total = int(mag.sum())
    max_d = int(np.flatnonzero(mag)[-1])

    print(f"compared:    {len(shared)} tensors (BF16, same name and shape)")
    print(f"skipped:     {len(skipped)} tensors" + (f": {', '.join(skipped)}" if skipped else ""))

    print("\nOverall, |d| = BF16 steps between the base and fine-tuned value:")
    print(f"  {'|d|':>11s}  {'weights':>13s}  {'share':>7s}  {'cumulative':>10s}")
    cum = 0
    for lo, hi in buckets(max_d):
        c = int(mag[lo:hi + 1].sum())
        cum += c
        label = str(lo) if lo == hi else f"{lo}-{hi}"
        print(f"  {label:>11s}  {c:13,}  {c / total:7.2%}  {cum / total:10.2%}")

    changed = total - int(mag[0])
    up = int(h[SPAN:].sum())
    print(f"\n  changed weights that went up:   {up / changed:.2%}")
    print(f"  changed weights that went down: {(changed - up) / changed:.2%}")
    print(f"  median |d|: {median(mag)}    max |d|: {max_d:,}")

    print("\nBy tensor type, most moved first:")
    cols = ["|d|=0", "|d|<=1", "|d|<=4", "|d|<=16", "median", "max"]
    print(f"  {'type':34s}" + "".join(f"{c:>9s}" for c in cols))
    rows = []
    for k, kh in by_kind.items():
        m = magnitude(kh)
        n = m.sum()
        share = [m[: t + 1].sum() / n for t in (0, 1, 4, 16)]
        rows.append((k, share, median(m), int(np.flatnonzero(m)[-1])))
    for k, share, med, mx in sorted(rows, key=lambda r: r[1][1]):
        print(f"  {k:34s}" + "".join(f"{s:9.2%}" for s in share) + f"{med:9d}{mx:9,}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
