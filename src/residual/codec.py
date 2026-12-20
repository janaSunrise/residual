"""Code a fine-tuned bf16 tensor against its base tensor.

The fine-tune is predicted from the base plus a low-rank update, stored as two thin bf16 matrices.
Then only the prediction's error is coded, with rANS and probabilities learned while coding.
The decoder repeats every step, so it gets back the exact bits.
"""

import math
from typing import Any

import constriction
import numpy as np

from residual.bf16 import exponent, ordered, unordered

# constriction is compiled and ships no type stubs, so type checkers can't see its classes.
AnsCoder: Any = constriction.stream.stack.AnsCoder  # type: ignore[attr-defined]
CATEGORICAL: Any = constriction.stream.model.Categorical(perfect=False)  # type: ignore[attr-defined]
UNIFORM: Any = constriction.stream.model.Uniform()  # type: ignore[attr-defined]

RANKS = (0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
LIMITS = (4, 16, 64)  # |error| up to this gets its own symbol
TOPS = (0, 1, 2)  # high bits of a large error that go into its symbol
ALPHAS = (0.5, 0.1, 0.02, 0.005)  # how much probability an unseen symbol gets
FLIPS = ("none", "base sign", "rounding side")
MAX_ROUNDS = 2000
LOWEST, HIGHEST = -40, 60  # range of scale classes
LgammaFn = np.vectorize(math.lgamma)


def values(bits: np.ndarray) -> np.ndarray:
    """bf16 bit patterns to float64 values."""
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float64 values to bf16 bit patterns, via float32, to nearest with ties to even."""
    wide = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    return ((wide + 0x7FFF + ((wide >> 16) & 1)) >> 16).astype(np.uint16)


def step(bits: np.ndarray) -> np.ndarray:
    """Gap between neighbouring bf16 values around each weight: 2^(exponent - 134)."""
    return np.ldexp(1.0, np.maximum(exponent(bits).astype(np.int64), 1) - 134)


def rounding(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Round to bf16, and say where x sat: -0.5 to 0.5 of a step from the rounded value."""
    pred = to_bf16(x)
    # Infinite or NaN weights have no position. It is only a context, so any fixed value works.
    with np.errstate(invalid="ignore"):
        tie = (x - values(pred)) / step(pred)
    return pred, np.nan_to_num(tie, nan=0.0, posinf=0.0, neginf=0.0)


def predict(base: np.ndarray, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict the fine-tune as bf16(base + left @ right).

    The products are added one rank at a time, in a fixed order. A matrix product may add them in
    a different order on another machine, and the decoder must get the same bits as the encoder.
    """
    x = values(base)
    for k in range(left.shape[1]):
        x += np.outer(values(left[:, k]), values(right[k]))
    return rounding(x)


def symbols(
    error: np.ndarray, limit: int, top: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Split errors into rANS symbols and raw bits.

    |error| <= limit is its own symbol. A larger one is a symbol for its sign, its bit length and
    its top bits below the leading 1. The bits below those are stored raw.
    Returns the symbols, the raw values, their widths in bits, and the number of symbols.
    """
    size = np.abs(error)
    length = np.frexp(size)[1]
    smallest = int(np.frexp(limit + 1)[1])
    big = size > limit
    low_bits = np.maximum(length - 1, 0)
    width = np.where(big, low_bits - np.minimum(top, low_bits), 0)
    low = np.where(big, size - (1 << low_bits), 0)
    bucket = 2 * (length - smallest) + (error < 0)
    sym = np.where(big, 2 * limit + 1 + (bucket << top) + (low >> width), error + limit)
    n_sym = 2 * limit + 1 + (2 * (16 - smallest + 1) << top)
    return sym.astype(np.int32), low & ((1 << width) - 1), width, n_sym


def big_widths(sym: np.ndarray, limit: int, top: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For decoding: which symbols are large errors, their buckets, and their raw widths."""
    smallest = int(np.frexp(limit + 1)[1])
    index = sym.astype(np.int64) - (2 * limit + 1)
    big = index >= 0
    bucket = np.where(big, index >> top, 0)
    length = smallest + bucket // 2
    width = np.where(big, length - 1 - np.minimum(top, length - 1), 0)
    return big, index, width


def errors(sym: np.ndarray, raw: np.ndarray, limit: int, top: int) -> np.ndarray:
    """Inverse of symbols()."""
    smallest = int(np.frexp(limit + 1)[1])
    big, index, width = big_widths(sym, limit, top)
    bucket, high = index >> top, index & ((1 << top) - 1)
    length = smallest + bucket // 2
    size = (1 << np.maximum(length - 1, 0)) + (high << width) + raw
    return np.where(big, np.where(bucket % 2 == 1, -size, size), sym - limit)


def levels(ft: np.ndarray, pred: np.ndarray, lines: bool) -> tuple[np.ndarray, np.ndarray]:
    """Size of the prediction error per row and per column, as integer levels of 2 per doubling.

    Rows are absolute, from -255 to 0. Columns are relative to the whole tensor, from -128 to 127.
    The decoder gets these levels as side information, one byte each. For a vector or a small
    tensor that costs too much, so without lines every row gets the level of the whole tensor.
    """
    with np.errstate(invalid="ignore"):
        err = values(ft) - values(pred)
    # Infinite or NaN errors would make every level NaN. Count them as 0: levels are only contexts.
    err = np.nan_to_num(err, nan=0.0, posinf=0.0, neginf=0.0)
    row = np.sqrt((err**2).mean(1))
    col = np.sqrt((err**2).mean(0))
    total = np.sqrt((err**2).mean())
    with np.errstate(divide="ignore", invalid="ignore"):
        row_lv = np.where(row > 0, np.round(2 * np.log2(row)), -255)
        col_lv = np.where(col > 0, np.round(2 * np.log2(col / total)), -128)
        if not lines:
            row_lv = np.full(row.size, np.round(2 * np.log2(total)) if total > 0 else -255)
            col_lv = np.zeros(col.size)
    return np.clip(row_lv, -255, 0).astype(np.int64), np.clip(col_lv, -128, 127).astype(np.int64)


def contexts(row_lv, col_lv, pred, tie, near_tie: bool) -> tuple[np.ndarray, int]:
    """Context of each weight: the expected error size in bf16 steps, and maybe how near a tie.

    The class is 2 * log2(row size * column size / step), so one class is half a doubling.
    """
    # exponent() gives unsigned ints, which would wrap below zero, so widen them first.
    exps = np.maximum(exponent(pred).astype(np.int64), 1)
    cls = row_lv[:, None] + col_lv[None, :] - 2 * (exps - 134)
    cls = (np.clip(cls, LOWEST, HIGHEST) - LOWEST).ravel()
    n_cls = HIGHEST - LOWEST + 1
    if not near_tie:
        return cls, n_cls
    near = np.minimum((np.abs(tie) * 16).astype(np.int64), 7).ravel()
    return cls * 8 + near, n_cls * 8


def flip_signs(flip: int, base: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """+1 or -1 per weight, so that the sign of an error lines up with something known."""
    if flip == 1:
        return np.where(base.ravel() >> 15 == 1, -1, 1)
    if flip == 2:
        return np.where(tie.ravel() < 0, -1, 1)
    return np.ones(base.size, dtype=np.int64)


def adaptive_cost(sym: np.ndarray, ctx: np.ndarray, n_sym: int, n_ctx: int) -> tuple[float, int]:
    """Bits an adaptive coder needs for these symbols, and the best alpha.

    The coder learns the counts per context as it goes. The total has a closed form.
    """
    counts = np.bincount(ctx * n_sym + sym, minlength=n_ctx * n_sym).reshape(n_ctx, n_sym)
    used = counts[counts > 0].astype(np.float64)
    totals = counts.sum(1)
    totals = totals[totals > 0].astype(np.float64)
    best = (math.inf, 0)
    for i, alpha in enumerate(ALPHAS):
        nats = (LgammaFn(totals + alpha * n_sym) - math.lgamma(alpha * n_sym)).sum()
        nats -= (LgammaFn(used + alpha) - math.lgamma(alpha)).sum()
        best = min(best, (nats / math.log(2), i))
    return best


def blocks(size: int) -> list[tuple[int, int]]:
    """Counts update between blocks. A block is 1/8 of the symbols before it, from 64 to 16384.

    So a block is never coded with counts much older than itself.
    """
    out, start = [], 0
    while start < size:
        length = min(max(64, start // 8), 16384)
        out.append((start, min(start + length, size)))
        start += length
    return out


def encode_adaptive(coder, sym, ctx, n_sym: int, n_ctx: int, alpha: float) -> None:
    """Each block is coded with the counts of all blocks before it.

    rANS decodes the last write first, so the blocks are written from last to first. The counts
    before a block are the total counts minus that block and every block after it.
    """
    counts = np.bincount(ctx * n_sym + sym, minlength=n_ctx * n_sym).reshape(n_ctx, n_sym)
    counts = counts.astype(np.float64)
    for start, end in reversed(blocks(sym.size)):
        part = ctx[start:end] * n_sym + sym[start:end]
        counts -= np.bincount(part, minlength=n_ctx * n_sym).reshape(n_ctx, n_sym)
        coder.encode_reverse(sym[start:end], CATEGORICAL, counts[ctx[start:end]] + alpha)


def decode_adaptive(coder, ctx, n_sym: int, n_ctx: int, alpha: float) -> np.ndarray:
    counts = np.zeros((n_ctx, n_sym))
    sym = np.empty(ctx.size, dtype=np.int32)
    for start, end in blocks(ctx.size):
        sym[start:end] = coder.decode(CATEGORICAL, counts[ctx[start:end]] + alpha)
        part = ctx[start:end] * n_sym + sym[start:end]
        counts += np.bincount(part, minlength=n_ctx * n_sym).reshape(n_ctx, n_sym)
    return sym


def encode_raw(coder, raw: np.ndarray, width: np.ndarray) -> None:
    wide = width > 0
    if wide.any():
        coder.encode_reverse(
            raw[wide].astype(np.int32), UNIFORM, (1 << width[wide]).astype(np.int32)
        )


def decode_raw(coder, width: np.ndarray) -> np.ndarray:
    raw = np.zeros(width.size, dtype=np.int64)
    wide = width > 0
    if wide.any():
        raw[wide] = coder.decode(UNIFORM, (1 << width[wide]).astype(np.int32))
    return raw


def bytes_of(coder, count: int) -> np.ndarray:
    return coder.decode(UNIFORM, np.full(count, 256, dtype=np.int32)).astype(np.int64)


def write_bytes(coder, data: np.ndarray) -> None:
    if data.size:
        coder.encode_reverse(
            data.astype(np.int32), UNIFORM, np.full(data.size, 256, dtype=np.int32)
        )


def factor_cost(factor: np.ndarray) -> float:
    """Bits for a bf16 factor: the exponent byte coded adaptively, sign and mantissa raw."""
    exps = ((factor >> 7) & 0xFF).astype(np.int32).ravel()
    return adaptive_cost(exps, np.zeros_like(exps), 256, 1)[0] + 8 * factor.size


def cost(base, ft, pred, tie, opts: dict) -> tuple[float, int]:
    """Estimated bits for the error given a prediction, plus side information. Also the alpha."""
    row_lv, col_lv = levels(ft, pred, opts["lines"])
    ctx, n_ctx = contexts(row_lv, col_lv, pred, tie, opts["near_tie"])
    error = (ordered(ft) - ordered(pred)).ravel() * flip_signs(opts["flip"], base, tie)
    sym, _, width, n_sym = symbols(error, opts["limit"], opts["top"])
    bits, alpha = adaptive_cost(sym, ctx, n_sym, n_ctx)
    side = 8 * (row_lv.size + col_lv.size) if opts["lines"] else 8
    return bits + width.sum() + side + 56, alpha


def fit(base, ft, left, right) -> tuple[np.ndarray, np.ndarray, int]:
    """Refit a low-rank update so that its rounding matches as many fine-tuned weights as possible.

    Each fine-tuned weight gives a range: the values that round to it. Repeat: clip the update into
    those ranges, then refit both factors by least squares. Stop when the exact share stalls.
    """
    ord_ft = ordered(ft)
    with np.errstate(invalid="ignore", over="ignore"):
        lo = (values(ft) + values(unordered(ord_ft - 1))) / 2 - values(base)
        hi = (values(ft) + values(unordered(ord_ft + 1))) / 2 - values(base)
    # Infinite or NaN weights give no usable range. The fit only searches for a predictor, and the
    # decoder never repeats it, so any fixed value works.
    lo = np.nan_to_num(lo, nan=0.0, posinf=0.0, neginf=0.0)
    hi = np.nan_to_num(hi, nan=0.0, posinf=0.0, neginf=0.0)
    ridge = 1e-12 * np.eye(left.shape[1])
    last = 0.0
    done = 0
    while done < MAX_ROUNDS:
        x = np.clip(left @ right, lo, hi)
        gram = right @ right.T
        left = np.linalg.solve(gram + ridge * np.trace(gram), right @ x.T).T
        gram = left.T @ left
        right = np.linalg.solve(gram + ridge * np.trace(gram), left.T @ x)
        done += 1
        if done % 100 == 0:
            exact = float((to_bf16(values(base) + left @ right) == ft).mean())
            if exact - last < 0.001:
                break
            last = exact
    return left, right, done


def encode(
    base_bits: np.ndarray, ft_bits: np.ndarray, shape: tuple[int, ...]
) -> tuple[np.ndarray, dict]:
    """Code ft_bits given base_bits. Returns the compressed words and what was chosen."""
    rows = shape[0] if len(shape) == 2 else 1
    base = np.asarray(base_bits).reshape(rows, -1)
    ft = np.asarray(ft_bits).reshape(rows, -1)
    opts = {"lines": True, "limit": 16, "top": 2, "near_tie": True, "flip": 2}

    # Rank: try the SVD of the update at each rank and keep the cheapest estimate.
    best = (cost(base, ft, base, np.zeros(base.shape), opts)[0], 0, None, None)
    if rows > 1:
        with np.errstate(invalid="ignore"):
            update = values(ft) - values(base)
        # The SVD fails on infinite or NaN updates. It only looks for a predictor: count them as 0.
        update = np.nan_to_num(update, nan=0.0, posinf=0.0, neginf=0.0)
        u, s, vt = np.linalg.svd(update, full_matrices=False)
        for rank in RANKS[1:]:
            if rank > min(base.shape) // 4:
                break
            left = to_bf16(u[:, :rank] * np.sqrt(s[:rank]))
            right = to_bf16(np.sqrt(s[:rank])[:, None] * vt[:rank])
            pred, tie = rounding(values(base) + values(left) @ values(right))
            bits = cost(base, ft, pred, tie, opts)[0] + factor_cost(left) + factor_cost(right)
            best = min(best, (bits, rank, left, right), key=lambda item: item[0])
    _, rank, left, right = best
    rounds = 0
    if rank:
        fitted_left, fitted_right, rounds = fit(base, ft, values(left), values(right))
        fitted_left, fitted_right = to_bf16(fitted_left), to_bf16(fitted_right)
        pred, tie = rounding(values(base) + values(fitted_left) @ values(fitted_right))
        bits = (
            cost(base, ft, pred, tie, opts)[0]
            + factor_cost(fitted_left)
            + factor_cost(fitted_right)
        )
        if bits < best[0]:
            left, right = fitted_left, fitted_right
    else:
        left = np.zeros((rows, 0), dtype=np.uint16)
        right = np.zeros((0, base.shape[1]), dtype=np.uint16)
    pred, tie = predict(base, left, right)

    # Options: first the context and the flip, then the symbol split.
    for key, choices in (
        ("lines", (False, True)),
        ("near_tie", (False, True)),
        ("flip", (0, 1, 2)),
        ("limit", LIMITS),
        ("top", TOPS),
    ):
        opts[key] = min(
            choices, key=lambda value: cost(base, ft, pred, tie, {**opts, key: value})[0]
        )
    estimate, alpha = cost(base, ft, pred, tie, opts)
    estimate += factor_cost(left) + factor_cost(right) if rank else 0

    row_lv, col_lv = levels(ft, pred, opts["lines"])
    ctx, n_ctx = contexts(row_lv, col_lv, pred, tie, opts["near_tie"])
    error = (ordered(ft) - ordered(pred)).ravel() * flip_signs(opts["flip"], base, tie)
    sym, raw, width, n_sym = symbols(error, opts["limit"], opts["top"])

    # The decoder reads: header, factors, levels, symbols, raw bits. rANS decodes the last write
    # first, so they are written in the opposite order.
    coder = AnsCoder()
    encode_raw(coder, raw, width)
    encode_adaptive(coder, sym, ctx, n_sym, n_ctx, ALPHAS[alpha])
    if opts["lines"]:
        write_bytes(coder, np.concatenate([-row_lv, col_lv + 128]))
    else:
        write_bytes(coder, -row_lv[:1])
    if rank:
        for factor in (right, left):
            write_bytes(coder, ((factor >> 8) & 0x80 | factor & 0x7F).ravel())
        for factor in (right, left):
            exps = ((factor >> 7) & 0xFF).astype(np.int32).ravel()
            encode_adaptive(coder, exps, np.zeros_like(exps), 256, 1, 0.5)
    header = [
        rank,
        LIMITS.index(opts["limit"]),
        opts["top"],
        int(opts["near_tie"]),
        opts["flip"],
        alpha,
        int(opts["lines"]),
    ]
    write_bytes(coder, np.array(header))

    info = {"rank": rank, "rounds": rounds, "estimate": estimate, **opts}
    info["exact"] = float((pred == ft).mean())
    return coder.get_compressed(), info


def decode(base_bits: np.ndarray, shape: tuple[int, ...], words: np.ndarray) -> np.ndarray:
    """Rebuild the fine-tuned bits from the base bits and the compressed words."""
    rows = shape[0] if len(shape) == 2 else 1
    base = np.asarray(base_bits).reshape(rows, -1)
    cols = base.shape[1]
    coder = AnsCoder(words)
    rank, limit_index, top, near_tie, flip, alpha, lines = (int(v) for v in bytes_of(coder, 7))
    limit = LIMITS[limit_index]

    factors = []
    if rank:
        exps = [
            decode_adaptive(coder, np.zeros(size, dtype=np.int64), 256, 1, 0.5)
            for size in (rows * rank, rank * cols)
        ]
        signs = [bytes_of(coder, size) for size in (rows * rank, rank * cols)]
        for exp, rest in zip(exps, signs, strict=True):
            factors.append(
                ((rest & 0x80) << 8 | exp.astype(np.int64) << 7 | rest & 0x7F).astype(np.uint16)
            )
        left, right = factors[0].reshape(rows, rank), factors[1].reshape(rank, cols)
    else:
        left = np.zeros((rows, 0), dtype=np.uint16)
        right = np.zeros((0, cols), dtype=np.uint16)

    if lines:
        stored = bytes_of(coder, rows + cols)
        row_lv, col_lv = -stored[:rows], stored[rows:] - 128
    else:
        row_lv, col_lv = np.full(rows, -bytes_of(coder, 1)[0]), np.zeros(cols, dtype=np.int64)
    pred, tie = predict(base, left, right)
    ctx, n_ctx = contexts(row_lv, col_lv, pred, tie, bool(near_tie))
    n_sym = symbols(np.zeros(1, dtype=np.int64), limit, top)[3]
    sym = decode_adaptive(coder, ctx, n_sym, n_ctx, ALPHAS[alpha])
    raw = decode_raw(coder, big_widths(sym, limit, top)[2])
    error = errors(sym, raw, limit, top) * flip_signs(flip, base, tie)
    return unordered(ordered(pred).ravel() + error)
