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
