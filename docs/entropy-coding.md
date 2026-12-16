# Entropy coding

How a coder turns a probability table into bits. Background for the coder in residue.

## 1. Setup

The encoder takes the symbols and a probability table $p(s)$, and writes bits. The decoder takes the bits
and the same table, and gives back the symbols.

```mermaid
flowchart LR
    S[symbols] --> E[encoder] --> B[bits] --> D[decoder] --> S2[symbols]
    T[probability table] --> E
    T --> D
```

- The table is part of the output. Its size counts against the compression, and it grows with the number of
  contexts. With one table per base exponent, up to $2^8 = 256$ tables.
- The ideal cost of a symbol is $\ell(s) = \log_2 \frac{1}{p(s)}$ bits. Averaged over the symbols, that is
  $H$. A real coder is measured by how close its average length $L$ gets to $H$.

$H$ assumes the table matches the data. If the coder uses a table $q$ while the symbols follow $p$, each
symbol costs $\log_2 \frac{1}{q(s)}$, and the average is the **cross-entropy**:

```math
\sum_s p(s) \log_2 \frac{1}{q(s)} = H(p) + D(p \,\|\, q)
```

$D(p \,\|\, q) \ge 0$ is the extra cost of the wrong table, and it is 0 only when $q = p$.

## 2. Prefix-free codes

With variable-length codes, the decoder has to know where one codeword ends and the next begins.

| $d$ | codeword |
|---|---|
| 0 | `0` |
| +1 | `1` |
| −1 | `01` |

The bits `01` could mean `0, +1` or `−1`. This code can't be decoded uniquely.

A code is **prefix-free** if no codeword is the start of another one. Then the decoder reads bit by bit and
knows a codeword is complete as soon as it matches. No separators are needed.

Other uniquely decodable codes exist, but they are no better. Every uniquely decodable code satisfies the
Kraft inequality below (Kraft–McMillan), so a prefix-free code with the same lengths always exists.

**Kraft inequality.** A prefix-free code with lengths $\ell_1, \dots, \ell_n$ exists if and only if

```math
\sum_i 2^{-\ell_i} \le 1
```

Each codeword of length $\ell$ uses up $2^{-\ell}$ of the code space, so short codewords are expensive in
space. Choosing $\ell_i = \lceil \log_2 \frac{1}{p_i} \rceil$ satisfies the inequality, which gives a
prefix-free code with

```math
H \le L < H + 1
```

So a prefix-free code can always get within 1 bit per symbol of $H$. The bound is tight: as the largest
$p$ approaches 1, the loss approaches 1 bit.

## 3. Huffman coding

Huffman's algorithm gives the shortest average length of any prefix-free code.

1. Start with one node per symbol, weighted by its probability.
2. Merge the two lightest nodes into a parent whose weight is their sum.
3. Repeat until one node is left.
4. Label the two branches at each merge `0` and `1`. A symbol's codeword is the path from the root to it.

Example:

| $d$ | $p$ |
|---|---|
| 0 | 0.50 |
| +1 | 0.20 |
| −1 | 0.20 |
| +2 | 0.05 |
| −2 | 0.05 |

Merges: $\{+2, -2\} \to 0.10$, then $\{0.10, +1\} \to 0.30$, then $\{0.30, -1\} \to 0.50$, then
$\{0.50, 0\} \to 1.00$.

```mermaid
graph TD
    R(("1.00")) -->|0| Z["d = 0 (0.50)"]
    R -->|1| C(("0.50"))
    C -->|0| M1["d = −1 (0.20)"]
    C -->|1| B(("0.30"))
    B -->|0| P1["d = +1 (0.20)"]
    B -->|1| A(("0.10"))
    A -->|0| P2["d = +2 (0.05)"]
    A -->|1| M2["d = −2 (0.05)"]
```

| $d$ | $p$ | codeword | $\ell$ | $\log_2 \frac{1}{p}$ |
|---|---|---|---|---|
| 0 | 0.50 | `0` | 1 | 1.00 |
| −1 | 0.20 | `10` | 2 | 2.32 |
| +1 | 0.20 | `110` | 3 | 2.32 |
| +2 | 0.05 | `1110` | 4 | 4.32 |
| −2 | 0.05 | `1111` | 4 | 4.32 |

```math
L = 0.5 \cdot 1 + 0.2 \cdot 2 + 0.2 \cdot 3 + 0.05 \cdot 4 + 0.05 \cdot 4 = 1.90 \text{ bits},
\qquad H = 1.861 \text{ bits}
```

The Kraft sum is $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac1{16} + \tfrac1{16} = 1$: the code space is
used fully. Ties during merging (here the two 0.20 nodes) can give different trees, but always the same $L$.

**Decoding** walks the tree: start at the root, follow one branch per bit, output the symbol at a leaf,
go back to the root. The `|` marks are for reading only; the bit stream has no separators.

```
0 | 110 | 0 | 10 | 1111   →   0, +1, 0, −1, −2
```

In practice only the codeword lengths are stored (canonical Huffman): the codewords are rebuilt from the lengths
in a fixed order, so the table costs a few bits per symbol in the alphabet.

## 4. Where Huffman falls short

Codeword lengths are whole numbers, and every symbol costs at least 1 bit. The ideal cost usually isn't a
whole number:

| $p$ | $\log_2 \frac{1}{p}$ | Huffman |
|---|---|---|
| 0.50 | 1.00 | 1 |
| 0.20 | 2.32 | 2 or 3 |
| 0.90 | 0.15 | 1 |
| 0.99 | 0.0145 | 1 |

The loss is largest when one symbol dominates. With two symbols at $p = 0.9$ and $0.1$:

```math
H = 0.469 \text{ bits}, \qquad L_{\text{Huffman}} = 1 \text{ bit}
```

Huffman spends more than twice the limit.

Coding symbols in blocks reduces the loss. Coding pairs of the symbols above gives four symbols with
$p = 0.81, 0.09, 0.09, 0.01$, a Huffman code of lengths $1, 2, 3, 3$, and $0.645$ bits per original
symbol. But the alphabet grows as $k^n$ for blocks of $n$ symbols from an alphabet of size $k$. That is no
option for ULP distances, where $k$ is already in the thousands.

This matters for residue because its tables are often peaked. In a light fine-tune, $d = 0$ is the most
common value in many exponent rows. ZipNN codes with Huffman, and zstd codes literal bytes with Huffman,
so both pay this loss on such data.

Arithmetic coding and rANS remove the whole-bit limit: a symbol with $p = 0.9$ costs about $0.15$ bits.

## 5. Arithmetic coding

Arithmetic coding turns the whole message into one number. Each symbol owns a slice of $[0, 1)$ as wide
as its probability. $c(s)$ is the total probability of the symbols ordered before $s$:

| $d$ | $p$ | $c$ | slice |
|---|---|---|---|
| 0 | 0.8 | 0 | $[0, 0.8)$ |
| +1 | 0.1 | 0.8 | $[0.8, 0.9)$ |
| −1 | 0.1 | 0.9 | $[0.9, 1)$ |

The encoder starts with $[0, 1)$. For each symbol it keeps only that symbol's slice of the current
interval, with $w$ the width:

```math
\text{low} \leftarrow \text{low} + w \cdot c(s), \qquad w \leftarrow w \cdot p(s)
```

Message `0, 0, +1, 0`:

| after | interval | $w$ |
|---|---|---|
| 0 | $[0, 0.8)$ | 0.8 |
| 0 | $[0, 0.64)$ | 0.64 |
| +1 | $[0.512, 0.576)$ | 0.064 |
| 0 | $[0.512, 0.5632)$ | 0.0512 |

The final width is the product of the probabilities, so pointing into the interval takes

```math
\log_2 \frac{1}{w} = \sum_i \log_2 \frac{1}{p(s_i)} \text{ bits}
```

which is the sum of the ideal costs, with no rounding per symbol. Here it is 4.29 bits.

The output is the shortest binary fraction $x$ whose whole range $[x, x + 2^{-k})$ lies inside the
interval, so the decoder can place it whatever bits follow. Here that is `10001`, which is $0.53125$ and covers
$[0.53125, 0.5625)$. Ending the message costs at most 2 bits, once. On this 4-symbol message that hides the
gain: 5 bits, the same as Huffman with lengths 1, 2, 2. Over many symbols it disappears: per symbol,
$H = 0.922$ bits against $1.2$ for Huffman.

The decoder repeats the slicing. $0.53125$ lies in the `0` slice of $[0, 1)$, then in the `0` slice of
$[0, 0.8)$, and so on. It needs the message length, or an end symbol, to know when to stop.

Real coders use fixed-width integers instead of exact fractions, and send out the leading bits as soon as
both ends of the interval agree on them. The rounding costs very little. The price is speed: decoding needs
a division for every symbol.

## 6. rANS

rANS (range asymmetric numeral systems) keeps the coded message in a single integer state $x$. The
probabilities are rounded to integer frequencies $f(s)$ that sum to $M$, usually a power of two, with
cumulative frequencies $c(s)$:

```math
\text{encode:} \quad x' = \left\lfloor \frac{x}{f(s)} \right\rfloor M + c(s) + \bigl(x \bmod f(s)\bigr)
```

```math
\text{decode:} \quad r = x' \bmod M, \quad c(s) \le r < c(s) + f(s), \quad
x = f(s) \left\lfloor \frac{x'}{M} \right\rfloor + r - c(s)
```

Encoding multiplies $x$ by about $M / f(s) = 1 / p(s)$, so $\log_2 x$ grows by about $\log_2 \frac{1}{p(s)}$
bits. That is the ideal cost, and it can be fractional because $x$ carries the partial bits from one
symbol to the next. Decoding finds the symbol from the remainder $r$, then undoes the encode step exactly.

Decoding returns the last encoded symbol first, like a stack. So the encoder works through the message
backwards.

Example: $M = 8$, frequencies $6, 1, 1$ for `0, +1, −1` ($c = 0, 6, 7$), start state $x = 8$, message
`0, 0, +1, 0`:

| encode | $x$ | $\log_2(x/8)$ |
|---|---|---|
| `0` (4th) | 10 | 0.32 |
| `+1` (3rd) | 86 | 3.43 |
| `0` (2nd) | 114 | 3.83 |
| `0` (1st) | 152 | 4.25 |

| $x$ | $r = x \bmod 8$ | decoded | new $x$ |
|---|---|---|---|
| 152 | 0 | `0` | 114 |
| 114 | 2 | `0` | 86 |
| 86 | 6 | `+1` | 10 |
| 10 | 2 | `0` | 8 |

The state grew by 4.25 bits. The ideal cost with these frequencies is $3 \log_2 \frac{8}{6} + \log_2 8 = 4.245$.
The decoder ends at the start state 8, which tells it the stream is finished.

The frequencies only approximate the probabilities: $0.8$ is not a multiple of $1/8$, so `0` gets
$6/8 = 0.75$, and `±1` get $1/8 = 0.125$. The cost per symbol is the cross-entropy (§1):

```math
0.8 \log_2 \frac{1}{0.75} + 0.1 \log_2 8 + 0.1 \log_2 8 = 0.332 + 0.3 + 0.3 = 0.932 \text{ bits}
```

against $H = 0.922$, so the rounding costs $D = 0.010$ bits per symbol. A larger $M$ makes the gap smaller.

**Renormalization.** Left alone, $x$ grows without bound. Real rANS keeps $x$ in a fixed range
$[L, 256L)$, with $L$ a multiple of $M$, and moves whole bytes between $x$ and the stream:

- encoder, before each symbol: while $x \ge 256 \cdot \frac{L}{M} \cdot f(s)$, write $x \bmod 256$ and set
  $x \leftarrow \lfloor x / 256 \rfloor$;
- decoder, after each symbol: while $x < L$, set $x \leftarrow 256 x + \text{next byte}$.

The two loops mirror each other exactly. The encoder produces bytes in reverse, so it fills the stream
from the back and the decoder reads it from the front. With $M$ a power of two, $x \bmod M$ and
$\lfloor x / M \rfloor$ are a mask and a shift, so decoding needs no division.

After the last symbol, the encoder writes its final state $x$ to the stream. It is written last, so it
lands at the front, and the decoder reads it first to start from. With $L = 2^{23}$, $x < 2^{31}$ fits in
4 bytes. This is a fixed cost per stream, which adds up over many small tensors.

| | arithmetic coding | rANS |
|---|---|---|
| state | an interval | one integer |
| order | first in, first out | last in, first out: encode backwards |
| decoding a symbol | multiply and divide | multiply, shift, table lookup |
| probabilities | any precision | integers summing to $M$ |
| table per symbol | can change freely | can change freely |

**For residue:**

- The decoder knows a weight's base exponent before it decodes the weight's $d$, so it can use that
  exponent's table. Switching tables costs nothing.
- Every symbol in a table needs $f(s) \ge 1$, so a table has at most $M$ symbols, typically $2^{12}$ to
  $2^{16}$. $d$ can take 131,071 values, most of them rare. Rare values have to share an entry, for example
  an escape symbol followed by the raw value, or a bucket of $|d|$ followed by its low bits. How to split
  them is still open.
- A real coder ends up above $H$ by the cross-entropy of its rounded tables plus the size of the stored
  tables.
