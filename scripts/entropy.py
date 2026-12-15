"""Measure how many bits per weight a fine-tune needs under different codings against its base.

Entropy H is the fewest bits per weight that a lossless coder can reach when it codes each
weight on its own from a fixed probability table (docs/concepts.md §4). So 16 / H is the best
compression ratio for that coding, and comparing H shows which coding leaves the least to
store, before any coder exists.

Each coding can be decoded back to the exact fine-tuned bits:
  raw          the fine-tuned bits on their own, without the base
  XOR          ft ^ base
  ULP          ordered(ft) - ordered(base), the number of BF16 steps moved
  ... | exp    the same, with a separate table for each exponent of the base weight

The decoder has the base, so it knows which table to use. The tables are pooled over the
whole model, and their own size is not counted.

A tensor the fine-tune left bit-identical is not coded at all: a flag per tensor says "copy it
from the base", and that flag is not counted either. So the codings against the base are
measured on the changed tensors only, then spread over all weights of the model. Without
that, the unchanged tensors would fill the tables with d = 0 and hide what the changed
tensors cost. raw has no base to copy from, so it covers every tensor.
"""

import sys
from pathlib import Path

import numpy as np

from residue.bf16 import BINS, SPAN, exponent, ordered
from residue.safetensors_header import read_bits, read_model


def entropy(counts: np.ndarray) -> float:
    """Shannon entropy in bits of the distribution given by a count array of any shape."""
    c = counts[counts > 0].astype(np.float64)
    p = c / c.sum()
    return float((p * np.log2(1 / p)).sum())


def conditional(joint: np.ndarray) -> float:
    """H(value | exponent) for counts with one row per exponent.

    H(value | exp) = H(exp, value) - H(exp): the cost of both, minus the cost of the exponent,
    which the decoder already knows from the base.
    """
    return entropy(joint) - entropy(joint.sum(axis=1))


def add_joint(joint: np.ndarray, e: np.ndarray, v: np.ndarray) -> None:
    """Add 1 to joint[e, v] for each pair (e, v).

    One bincount over a combined index is much faster than a loop. The index only covers the
    exponent rows this tensor uses, to keep the temporary array small.
    """
    lo, hi = int(e.min()), int(e.max())
    width = joint.shape[1]
    key = (e.astype(np.int64) - lo) * width + v
    joint[lo:hi + 1] += np.bincount(key, minlength=(hi - lo + 1) * width).reshape(-1, width)


def main(base_dir: str, ft_dir: str) -> None:
    base, ft = read_model(Path(base_dir)), read_model(Path(ft_dir))
    shared = [
        n for n in base
        if n in ft
        and base[n].shape == ft[n].shape
        and base[n].dtype == ft[n].dtype == "BF16"
    ]
    skipped = sorted((base.keys() | ft.keys()) - set(shared))

    # One row per base exponent. Rows that are never touched cost no memory, because the OS
    # only hands out zeroed pages when they are first written.
    raw = np.zeros(SPAN, dtype=np.int64)
    xor = np.zeros((256, SPAN), dtype=np.int64)
    ulp = np.zeros((256, BINS), dtype=np.int64)

    unchanged_tensors = 0
    for name in shared:
        a, b = read_bits(base[name]), read_bits(ft[name])
        raw += np.bincount(b, minlength=SPAN)
        if np.array_equal(a, b):
            unchanged_tensors += 1
            continue
        e = exponent(a)
        add_joint(xor, e, a ^ b)
        add_joint(ulp, e, ordered(b) - ordered(a) + (SPAN - 1))

    total = int(raw.sum())
    changed = int(ulp.sum())
    share = changed / total

    print(f"compared:    {len(shared)} tensors, {total:,} weights (BF16, same name and shape)")
    print(f"skipped:     {len(skipped)} tensors" + (f": {', '.join(skipped)}" if skipped else ""))
    print(f"unchanged:   {unchanged_tensors} tensors, {total - changed:,} weights ({1 - share:.2%}), copied from the base")

    h_raw = entropy(raw)
    print(f"\nWithout the base (raw): {h_raw:.3f} bits/weight, best ratio {16 / h_raw:.2f}x")

    # Summing over the exponent rows gives the plain histograms.
    results = [
        ("XOR", entropy(xor.sum(axis=0))),
        ("XOR | exp", conditional(xor)),
        ("ULP", entropy(ulp.sum(axis=0))),
        ("ULP | exp", conditional(ulp)),
    ]

    # Bits over the whole model = bits per changed weight x the share of weights that are changed.
    print("\nAgainst the base, H in bits/weight:")
    print(f"  {'coding':10s}  {'changed tensors':>15s}  {'whole model':>11s}  {'best ratio':>10s}")
    for label, h in results:
        h_model = h * share
        ratio = f"{16 / h_model:9.2f}x" if h_model else f"{'inf':>10s}"
        print(f"  {label:10s}  {h:15.3f}  {h_model:11.3f}  {ratio}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
