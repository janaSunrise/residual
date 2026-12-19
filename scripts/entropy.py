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

from residual.bf16 import BINS, SPAN, exponent, ordered
from residual.safetensors_header import read_bits, read_model


def entropy(counts: np.ndarray) -> float:
    """Shannon entropy in bits of the distribution given by a count array of any shape."""
    nonzero = counts[counts > 0].astype(np.float64)
    probs = nonzero / nonzero.sum()
    return float((probs * np.log2(1 / probs)).sum())


def conditional_entropy(counts_by_exp: np.ndarray) -> float:
    """H(value | exponent) for counts with one row per exponent.

    H(value | exp) = H(exp, value) - H(exp): the cost of both, minus the cost of the exponent,
    which the decoder already knows from the base.
    """
    return entropy(counts_by_exp) - entropy(counts_by_exp.sum(axis=1))


def add_counts(counts_by_exp: np.ndarray, exps: np.ndarray, values: np.ndarray) -> None:
    """Add 1 to counts_by_exp[exponent, value] for each weight.

    One bincount over a combined index is much faster than a loop. The index only covers the
    exponent rows this tensor uses, to keep the temporary array small.
    """
    low, high = int(exps.min()), int(exps.max())
    width = counts_by_exp.shape[1]
    index = (exps.astype(np.int64) - low) * width + values
    rows = np.bincount(index, minlength=(high - low + 1) * width).reshape(-1, width)
    counts_by_exp[low : high + 1] += rows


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

    # One row per base exponent. Rows that are never touched cost no memory, because the OS
    # only hands out zeroed pages when they are first written.
    raw_counts = np.zeros(SPAN, dtype=np.int64)
    xor_counts = np.zeros((256, SPAN), dtype=np.int64)
    ulp_counts = np.zeros((256, BINS), dtype=np.int64)

    unchanged_tensors = 0
    for name in shared:
        base_bits, ft_bits = read_bits(base[name]), read_bits(ft[name])
        raw_counts += np.bincount(ft_bits, minlength=SPAN)
        if np.array_equal(base_bits, ft_bits):
            unchanged_tensors += 1
            continue

        exps = exponent(base_bits)
        add_counts(xor_counts, exps, base_bits ^ ft_bits)
        add_counts(ulp_counts, exps, ordered(ft_bits) - ordered(base_bits) + (SPAN - 1))

    total_weights = int(raw_counts.sum())
    changed_weights = int(ulp_counts.sum())
    changed_share = changed_weights / total_weights

    print(
        f"compared:    {len(shared)} tensors, {total_weights:,} weights (BF16, same name and shape)"
    )
    print(f"skipped:     {len(skipped)} tensors" + (f": {', '.join(skipped)}" if skipped else ""))
    print(
        f"unchanged:   {unchanged_tensors} tensors, {total_weights - changed_weights:,} weights "
        f"({1 - changed_share:.2%}), copied from the base"
    )

    raw_bits = entropy(raw_counts)
    print(f"\nWithout the base (raw): {raw_bits:.3f} bits/weight, best ratio {16 / raw_bits:.2f}x")

    # Summing over the exponent rows gives the plain histograms.
    codings = [
        ("XOR", entropy(xor_counts.sum(axis=0))),
        ("XOR | exp", conditional_entropy(xor_counts)),
        ("ULP", entropy(ulp_counts.sum(axis=0))),
        ("ULP | exp", conditional_entropy(ulp_counts)),
    ]

    # Bits over the whole model = bits per changed weight x the share of weights that are changed.
    print("\nAgainst the base, H in bits/weight:")
    print(f"  {'coding':10s}  {'changed tensors':>15s}  {'whole model':>11s}  {'best ratio':>10s}")
    for coding, changed_bits in codings:
        model_bits = changed_bits * changed_share
        ratio = f"{16 / model_bits:9.2f}x" if model_bits else f"{'inf':>10s}"
        print(f"  {coding:10s}  {changed_bits:15.3f}  {model_bits:11.3f}  {ratio}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
