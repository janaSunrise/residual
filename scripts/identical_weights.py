"""Count the weights a fine-tune left unchanged bit-for-bit from its base model.

A weight is identical when all 16 bits of its BF16 pattern match in both models. An identical
weight does not need to be stored with the fine-tune, because it can be copied from the base.
So the identical share is how much space skipping unchanged weights would save. The breakdown
by tensor type and by layer shows whether they cluster, e.g. in whole tensors that could be skipped.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from residual.safetensors_header import read_bits, read_model

LAYER = re.compile(r"^model\.layers\.(\d+)\.")


def kind(name: str) -> str:
    """Tensor type without the layer index.

    'model.layers.7.mlp.up_proj.weight' -> 'mlp.up_proj.weight'
    """
    return LAYER.sub("", name)


def layer(name: str) -> int | None:
    """Layer index, or None for tensors outside the layers (embeddings, final norm)."""
    m = LAYER.match(name)
    return int(m.group(1)) if m else None


def group(rows: dict[str, tuple[int, int]], key) -> dict:
    """Sum (total, identical) over tensors that share key(name).

    Tensors whose key is None are left out.
    """
    out = defaultdict(lambda: [0, 0])
    for name, (n, s) in rows.items():
        k = key(name)
        if k is not None:
            out[k][0] += n
            out[k][1] += s
    return out


def main(base_dir: str, ft_dir: str) -> None:
    base, ft = read_model(Path(base_dir)), read_model(Path(ft_dir))
    shared = [
        n
        for n in base
        if n in ft and base[n].shape == ft[n].shape and base[n].dtype == ft[n].dtype == "BF16"
    ]
    skipped = sorted((base.keys() | ft.keys()) - set(shared))

    # per tensor: (total weights, identical weights)
    rows = {}
    for name in shared:
        a, b = read_bits(base[name]), read_bits(ft[name])
        rows[name] = (a.size, int(np.count_nonzero(a == b)))

    total = sum(n for n, _ in rows.values())
    same = sum(s for _, s in rows.values())
    untouched = [name for name, (n, s) in rows.items() if n == s]

    print(f"compared:    {len(rows)} tensors (BF16, same name and shape)")
    print(f"skipped:     {len(skipped)} tensors" + (f": {', '.join(skipped)}" if skipped else ""))

    print("\nOverall:")
    print(f"  weights identical:    {same:>13,} / {total:,}  ({same / total:.2%})")
    print(f"  tensors unchanged:    {len(untouched):>13,} / {len(rows):,}")
    for name in untouched:
        print(f"    {name}")

    print("\nBy tensor type, least identical first:")
    print(f"  {'type':34s} {'identical':>9s}  {'weights':>12s}")
    by_kind = group(rows, kind)
    for k, (n, s) in sorted(by_kind.items(), key=lambda kv: kv[1][1] / kv[1][0]):
        print(f"  {k:34s} {s / n:9.2%}  {n:12,}")

    print("\nBy layer (tensors outside the layers are not counted):")
    print(f"  {'layer':>5s}  {'identical':>9s}")
    for i, (n, s) in sorted(group(rows, layer).items()):
        print(f"  {i:5d}  {s / n:9.2%}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
