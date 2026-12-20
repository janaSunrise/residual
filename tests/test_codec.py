"""Round trips of residual.codec on made-up tensors: every case must decode to the exact bits."""

import numpy as np
import pytest

from residual.codec import decode, encode, to_bf16, values

RNG = np.random.default_rng(0)


def make_base(shape: tuple[int, ...]) -> np.ndarray:
    return to_bf16(RNG.normal(0, 0.02, shape))


def low_rank_update(base: np.ndarray, rank: int, scale: float) -> np.ndarray:
    """Like a merged LoRA: base plus a low-rank update, rounded to bf16."""
    left = RNG.normal(0, scale, (base.shape[0], rank))
    right = RNG.normal(0, 1, (rank, base.shape[1]))
    return to_bf16(values(base) + left @ right)


def round_trip(base: np.ndarray, ft: np.ndarray) -> dict:
    words, chosen = encode(base.ravel(), ft.ravel(), base.shape)
    assert np.array_equal(decode(base.ravel(), base.shape, words), ft.ravel())
    return chosen


def test_low_rank_update_is_found():
    base = make_base((96, 80))
    chosen = round_trip(base, low_rank_update(base, 4, 1e-4))
    assert chosen["rank"] >= 4
    assert chosen["exact"] > 0.9


def test_noisy_full_update():
    base = make_base((64, 48))
    ft = to_bf16(values(base) + RNG.normal(0, 1e-3, base.shape))
    round_trip(base, ft)


def test_one_dimensional_tensor():
    base = to_bf16(1 + RNG.normal(0, 0.1, 300))
    ft = to_bf16(values(base) + RNG.normal(0, 1e-3, base.shape))
    words, _ = encode(base, ft, base.shape)
    assert np.array_equal(decode(base, base.shape, words), ft)


@pytest.mark.parametrize("jump", [1.0, 100.0])
def test_sign_flips_and_large_jumps(jump):
    """Some weights cross zero or move far, which gives errors in the largest buckets."""
    base = make_base((40, 40))
    update = RNG.normal(0, 1e-3, base.shape)
    update[RNG.random(base.shape) < 0.05] = jump * RNG.choice([-1, 1])
    round_trip(base, to_bf16(values(base) + update))


def test_tiny_change():
    base = make_base((32, 32))
    ft = base.copy()
    ft[3, 5] ^= 1  # one weight moves by one step
    round_trip(base, ft)


def test_extreme_values():
    """The largest possible distances: weights jump between the largest bf16 values."""
    base = make_base((24, 24))
    ft = base.copy()
    ft[0, :4] = to_bf16(np.array([3e38, -3e38, 1e-38, -1e-38]))
    base[1, :2] = to_bf16(np.array([3e38, -3e38]))
    ft[1, :2] = to_bf16(np.array([-3e38, 3e38]))
    round_trip(base, ft)


def test_infinite_and_nan_weights_with_a_prediction():
    """A low-rank update on a tensor that also holds infinite and NaN weights."""
    base = make_base((96, 80))
    ft = low_rank_update(base, 4, 1e-4)
    base[2, :3] = to_bf16(np.array([np.inf, np.nan, 1.0]))
    ft[2, :3] = to_bf16(np.array([-np.inf, np.nan, np.inf]))
    chosen = round_trip(base, ft)
    assert chosen["rank"] >= 4


def test_vector_uses_one_level():
    """A norm weight: per-row and per-column levels would cost more than they help."""
    base = to_bf16(1 + RNG.normal(0, 0.1, 576))
    ft = to_bf16(values(base) + RNG.normal(0, 1e-3, base.shape))
    words, chosen = encode(base, ft, base.shape)
    assert np.array_equal(decode(base, base.shape, words), ft)
    assert not chosen["lines"]
    assert words.nbytes * 8 / base.size < 8
