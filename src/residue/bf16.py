"""Helpers for BF16 bit patterns, held as uint16 arrays (see safetensors_header.read_bits)."""

import numpy as np

# ordered() maps the 2^16 patterns onto -2^15 .. 2^15 - 1,
# so a distance d lies in -(2^16 - 1) .. 2^16 - 1.
SPAN = 1 << 16
BINS = 2 * SPAN - 1  # one histogram bin per possible d; bin i holds d = i - (SPAN - 1)


def ordered(bits: np.ndarray) -> np.ndarray:
    """Map BF16 bit patterns to integers that sort in the same order as the values they encode.

    Non-negative patterns already do: 0x0000 is +0 and each +1 is the next larger value.
    Negative patterns (sign bit set) count the other way, so they are mirrored below zero:
    -0 -> -1, the next value down -> -2, and so on. Neighbouring BF16 values then differ by
    exactly 1, and no two patterns share an integer, so a distance of 0 means identical bits.
    """
    x = bits.astype(np.int32)
    return np.where(x & 0x8000, -(x & 0x7FFF) - 1, x)


def unordered(values: np.ndarray) -> np.ndarray:
    """Inverse of ordered(): map the integers back to BF16 bit patterns."""
    return np.where(values < 0, (-values - 1) | 0x8000, values).astype(np.uint16)


def exponent(bits: np.ndarray) -> np.ndarray:
    """The 8 exponent bits, 0..255: s|eeeeeeee|mmmmmmm shifted right past the 7 mantissa bits."""
    return (bits >> 7) & 0xFF
