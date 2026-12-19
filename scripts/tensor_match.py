"""Check that a base model and its fine-tune line up tensor for tensor.

A fine-tuned weight can only be compared with the base weight at the same position if both
tensors have the same name, shape and dtype. This lists the tensors found in only one model,
and the tensors whose shape or dtype differ.
"""

import sys
from collections import Counter
from math import prod
from pathlib import Path

from residual.safetensors_header import read_model


def main(base_dir: str, ft_dir: str) -> None:
    base, ft = read_model(Path(base_dir)), read_model(Path(ft_dir))

    # view behaves like a set
    both = sorted(base.keys() & ft.keys())
    only_base = sorted(base.keys() - ft.keys())
    only_ft = sorted(ft.keys() - base.keys())

    # mismatched tensors
    mismatched = [n for n in both if (base[n].dtype, base[n].shape) != (ft[n].dtype, ft[n].shape)]

    def params(tensors):
        return sum(prod(t.shape) for t in tensors)

    def nbytes(tensors):
        return sum(t.nbytes for t in tensors)

    print(f"tensors:   base={len(base)}  ft={len(ft)}  shared={len(both)}")
    print(f"params:    base={params(base.values()):,}  ft={params(ft.values()):,}")
    print(f"bytes:     base={nbytes(base.values()):,}  ft={nbytes(ft.values()):,}")

    base_dtypes = dict(Counter(t.dtype for t in base.values()))
    ft_dtypes = dict(Counter(t.dtype for t in ft.values()))

    print(f"dtypes:    base={base_dtypes}  ft={ft_dtypes}")
    print(f"only in base: {only_base or 'none'}")
    print(f"only in ft:   {only_ft or 'none'}")
    print(f"shape/dtype mismatches: {len(mismatched)}")
    for n in mismatched:
        print(f"  {n}: {base[n].dtype}{list(base[n].shape)} vs {ft[n].dtype}{list(ft[n].shape)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
