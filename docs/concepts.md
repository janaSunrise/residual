# Concepts: study notes

Notes on the background behind residue, written while learning it.

## 1. bf16 layout

16 bits = `s | eeeeeeee | mmmmmmm`: 1 sign bit, 8 exponent bits, 7 mantissa bits.

```math
x = (-1)^s \cdot 2^{\,e-127} \cdot \left(1 + \frac{m}{2^7}\right)
```

- **Exponent** $e$: the coarse scale, i.e. which power of two.
- **Mantissa** $m$: the position between that power of two and the next. 7 bits → only 128 steps per power of two.
- **ULP** (unit in last place): the size of one step, $\mathrm{ulp}(x) = 2^{\,e-134}$. It scales with the exponent, so small weights have small ULPs.

Useful fact: for two floats with the same sign, comparing their bit patterns as unsigned integers gives the same
ordering as comparing the values. Neighbouring floats are neighbouring integers.

## 2. Why a fine-tune is "nearly identical" to its base

Fine-tuning moves each weight by a small $\Delta$ relative to its size. In bf16 this usually means:
- the sign and exponent stay the same, and only the low mantissa bits change;
- many weights don't change at all. If $|\Delta| < \tfrac12\,\mathrm{ulp}(w)$, rounding back to bf16 erases the update.

So the information in a fine-tune is mostly *"which weights moved, and by how many steps"*.

## 3. Two lossless ways to take the difference

Treat each bf16 as a 16-bit integer. The decoder already has `base`.

| Transform | Encode | Decode | Strength | Weakness |
|---|---|---|---|---|
| **XOR** | `d = ft ^ base` | `ft = base ^ d` | unchanged → `0`; high bits → `0` | crossing a power of two flips many bits |
| **ULP diff** | `d = ft − base` (int) | `ft = base + d` | "moved $k$ steps" → small $k$, even across a power of two | a sign flip gives a huge `d` (rare, needs an escape) |

Worked examples (computed, not hand-made):

```
small move      base 0 01111000 1001001   ft 0 01111000 1001011
                XOR  0 00000000 0000010   (=2)      ULP diff = +2
boundary cross  base 0 01110111 1111111   ft 0 01111000 0000000
                XOR  0 00001111 1111111   (=2047)   ULP diff = +1
```

A one-step move costs 11 set bits under XOR but is just $+1$ as a ULP diff. Which transform wins on real
models is an empirical question; measuring it on real model pairs comes first.

## 4. Entropy: the limit on lossless compression

Shannon entropy is the lower bound for any lossless coder *under a given model of the data*:

```math
H(D) = -\sum_{d} p(d)\,\log_2 p(d) \quad \text{bits per symbol}
```

For bf16 weights (16 bits each):

```math
\text{ratio} \le \frac{16}{H}
\qquad 2\times \Rightarrow H \le 8,\quad 4\times \Rightarrow H \le 4,\quad 5\times \Rightarrow H \le 3.2
```

$H$ can be measured directly from a histogram before any codec exists.

### 4.1 What one changed weight costs

Mixture model: a fraction $p$ of the weights is unchanged, and each changed weight costs $c$ bits:

```math
H \approx h(p) + (1-p)\,c, \qquad h(p) = -p\log_2 p - (1-p)\log_2(1-p)
```

If the moves (in ULPs) are roughly Gaussian with standard deviation $\sigma$, then $c$ is close to the entropy of a
Gaussian rounded to integers:

```math
c \approx \log_2 \sigma + \tfrac12 \log_2(2\pi e) \approx \log_2 \sigma + 2.05
```

| $\sigma$ (ULPs) | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| $c$ (bits) | ≈2.1 | ≈4.1 | ≈6.1 | ≈8.1 |
| ratio if every weight moves | ≈7.6× | ≈4× | ≈2.6× | ≈2× |

**Every doubling of the move size costs one more bit.** This is the real limit. No coder can remove noise that is
truly random. Only a better *prediction* of the fine-tuned weight shrinks $\sigma$.

### 4.2 Context: information the decoder already has

Conditioning never increases entropy: $H(D \mid C) \le H(D)$. In practice each context costs a probability table.
The decoder holds the whole base model, so **anything computed from the base is free context**.

The obvious one is the **base weight's exponent**. A move of absolute size $\Delta$ is

```math
k = \frac{\Delta}{\mathrm{ulp}(w)} = \Delta \cdot 2^{\,134-e} \ \text{ULPs}
```

so each step down in exponent doubles $k$ and adds about one bit (§4.1). Coding the deltas separately for each
exponent value removes that spread. That is what "exponent-aware" means here.

## 5. Entropy coders: turning $H$ into bytes

- **zstd / gzip** (LZ + entropy stage): built to find repeated byte strings. Numeric noise has few repeats, so they get well short of $H$.
- **Huffman**: whole bits per symbol, so at least 1 bit each. Wasteful when one symbol (e.g. `0`) has $p > 0.5$.
- **Arithmetic coding / rANS**: fractional bits per symbol, within ~0.1% of $H$, and an easy switch between
  probability tables per context. rANS is the fast modern variant.

## 6. Glossary

- **safetensors**: the Hugging Face weight format. A JSON header (names, dtypes, shapes, offsets) followed by raw tensor bytes. Can be memory-mapped.
- **Bit plane**: bit $k$ of every weight in a tensor. In a delta, the sign plane is ~all zero and the lowest mantissa plane is noisy.
- **Lossless / bit-exact**: $\mathrm{decode}(\mathrm{encode}(x)) = x$, byte for byte. Checked with a hash per tensor.
- **Base / fine-tune (ft)**: the original model, and the model obtained by training it further.
