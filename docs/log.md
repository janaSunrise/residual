# Experiment log

What was tried to store a fine-tune in fewer bits, given its base model, and what each idea gave.

## Summary

| whole model | best existing tool | `residual.codec` |
|---|---|---|
| SmolLM2-135M, full fine-tune | 1.85× (ZipNN delta) | **2.25×** |
| Qwen2.5-0.5B, merged LoRA | 3.64× (BitX) | **61.1×** |

Every tensor decodes bit for bit. Three ideas carry the result:

1. Code how many bf16 steps each weight moved, with rANS, in contexts that say how big the move is
   expected to be (sections 1 and 2).
2. Predict the update as a low-rank matrix, and code only the error of that prediction (section 2, round 3).
3. Fit the low-rank matrix so that it rounds to the fine-tuned weights, not just close to them (round 5).

The third idea is what makes merged LoRAs so small. Full fine-tunes gain much less: their update is mostly
not low rank.

## Setup

Two model pairs are considered. Most experiments use one tensor from each: `model.layers.0.self_attn.q_proj.weight`.

| base | fine-tune | how it was fine-tuned | tensor shape |
|---|---|---|---|
| HuggingFaceTB/SmolLM2-135M | HuggingFaceTB/SmolLM2-135M-Instruct | full fine-tune (SFT and DPO) | 576 × 576 |
| Qwen/Qwen2.5-0.5B-Instruct | vindows/qwen2.5-0.5b-text-to-sql-merged | LoRA with $r = 16$, $\alpha = 32$, merged into the weights | 896 × 896 |

- $d$ is how many bf16 steps a weight moved: `ordered(ft) - ordered(base)` from `src/residual/bf16.py`.
  Two neighbouring bf16 values are 1 step apart.
- All sizes are in bits per weight. A raw bf16 weight is 16 bits, so the compression ratio is
  $16 / \text{bits}$.
- The bound is $H(d \mid \text{exp})$: the entropy of $d$ when the coder knows the exponent of the base
  weight. It is the best possible size for coding each $d$ on its own with only that knowledge, before the
  cost of storing tables.

| | SmolLM2 | Qwen |
|---|---|---|
| bound $H(d \mid \text{exp})$ | 7.018 (2.28×) | 2.768 (5.78×) |

## 1. rANS with one table per exponent

Script: `scripts/rans_tensor.py`. It codes with the rANS coder from the constriction library, decodes
again and checks every weight bit for bit. Each step below keeps the steps before it.

1. **Escapes.** Most values of $d$ are rare, and every symbol needs a table entry. So only small values,
   $|d| \le K$, get their own symbol. A larger $d$ gets one shared escape symbol, followed by the weight's
   16 bits stored raw. Table entries are 32-bit counts.
2. **Bucketed escapes.** Storing 16 raw bits for an escape is wasteful when $d$ is, say, 300. Instead, the
   escape symbol says the sign of $d$ and how many bits $|d|$ has (its bucket). Then only the bits below
   the leading 1 are stored raw. For $d = -300$: the symbol says "negative, 9 bits", then 8 raw bits.
3. **Top bits.** Small values are more common even inside a bucket. So the top $t$ of those raw bits are
   moved into the symbol, where rANS can code them by their frequency.
4. **Rescaled tables.** The decoder does not need exact counts, only the same table the encoder used. So
   each table is rescaled until its largest count is $2^P - 1$, and each entry is stored in $P$ bits. A
   symbol that occurs keeps a count of at least 1, so it can still be coded.
5. **$P$ per tensor.** The best $P$ differs between tensors. The cost of every $P$ from 1 to 16 is
   estimated from the counts alone, without coding, and the cheapest is used. $P$ itself takes 4 bits.

The estimate in step 5 is the code length with the rounded table, plus the size of the tables. $n_s$ are
the real counts, $q_s$ the rescaled ones, and $A$ is the number of symbols.

```math
\text{bits}(P) = \sum_{\text{tables}} \sum_s n_s \log_2 \frac{\sum_{s'} q_{s'}}{q_s} + \text{tables} \cdot A \cdot P
```

It is within 0.0003 bits per weight of the real coded size.

| step | SmolLM2 | Qwen |
|---|---|---|
| 1. escapes with 16 raw bits | 8.623 (1.86×), $K = 64$ | 2.976 (5.38×), $K = 64$ |
| 2. bucketed escapes | 7.448 (2.15×), $K = 4$ | 2.853 (5.61×), $K = 16$ |
| 3. top bits | 7.429 (2.15×), $t = 1$ | 2.853 (5.61×), $t = 0$ |
| 4. rescaled tables, best fixed $P$ | 7.241 (2.21×), $t = 2$, $P = 6$ | 2.818 (5.68×), $P = 12$ |
| 5. $P$ chosen per tensor | 7.241 (2.21×), $P = 6$ | 2.817 (5.68×), $P = 11$ |

What this showed:

- rANS itself is not the problem. It stays within 0.01 bits per weight of the entropy of its symbols. The
  losses are in the escapes and in the tables.
- More top bits only pay once tables are cheap, because each extra bit doubles the escape part of a table.
- Rounding a table makes it slightly wrong, which costs a little extra: the $D$ in $H + D$. At $P = 12$ that
  is under 0.001 bits per weight. A peaked table needs a larger $P$. On Qwen, $P = 6$ costs 0.149 bits per
  weight, because rare symbols get rounded up to $1/2^P$ of the most common one and take probability away
  from it.

## 2. Contexts and predictors (estimated sizes)

Section 1 ends close to the bound. The bound only knows the exponent, so the way past it is to give the
coder more knowledge: a better context, or a prediction of the fine-tuned weight. These rounds compare ideas
by an estimate first. Only the winner gets built.

### How ideas are scored

Splitting the data into many contexts always looks good if the cost of the tables is ignored: each table
fits its own small slice of data perfectly. To keep the comparison fair, each idea is scored by the size an
**adaptive coder** would reach. Such a coder starts with no counts, codes each symbol with the counts seen
so far, and then adds the symbol to them. So it pays for learning, and nothing is stored up front. The total
does not depend on the order of the symbols, so it has a formula:

```math
L = \sum_c \left[ \log_2 \frac{\Gamma(n_c + \alpha A)}{\Gamma(\alpha A)}
  - \sum_s \log_2 \frac{\Gamma(n_{c,s} + \alpha)}{\Gamma(\alpha)} \right]
```

$n_{c,s}$ is how often symbol $s$ occurs in context $c$, $n_c$ is the total in $c$, and $A$ is the number of
symbols. $\alpha$ is how much probability an unseen symbol gets. The best of 0.5, 0.1, 0.02 and 0.005 is
used. Symbols use the bucketed escapes from section 1 with $K = 16$. Their raw bits, and any extra
information the decoder needs, are added to $L$.

```python
def adaptive_cost(sym, ctx, n_sym, n_ctx):
    counts = np.bincount(ctx * n_sym + sym, minlength=n_ctx * n_sym).reshape(n_ctx, n_sym)
    used = counts[counts > 0]
    totals = counts.sum(1)
    totals = totals[totals > 0]
    best = math.inf
    for alpha in (0.5, 0.1, 0.02, 0.005):
        nats = (lgamma(totals + alpha * n_sym) - math.lgamma(alpha * n_sym)).sum()
        nats -= (lgamma(used + alpha) - math.lgamma(alpha)).sum()
        best = min(best, nats / math.log(2))
    return best
```

### Round 1: what does the coder not know yet?

Ideas for extra context, each added to the exponent:

- **Sign of the base weight.** Fine-tuning might push positive and negative weights in different
  directions. One version flips $d$ for negative weights, so $d > 0$ always means "moved away from zero".
- **Row and column size.** Some rows or columns of a matrix may change much more than others. The size of
  each row and column is the RMS of its updates, $\Delta w = w_{\text{ft}} - w_{\text{base}}$. The decoder
  needs these sizes, so each one is sent as a 4-bit level.
- **Neighbours.** Weights next to a big update might be big too. The coder has already decoded the weight to
  the left and the one above.

Change in size against the exponent alone (negative is better):

| context | SmolLM2 | Qwen |
|---|---|---|
| exponent only | 7.323 | 2.801 |
| exponent and base sign | -0.070 | -0.000 |
| exponent, $d$ flipped for negative weights | -0.077 | -0.003 |
| exponent and row size | -0.024 | -0.173 |
| exponent and column size | -0.000 | -0.007 |
| scale class (below) | -0.055 | -0.207 |
| scale class, $d$ flipped for negative weights | **-0.137** | **-0.212** |
| neighbours | -0.001 | -0.099 |

The **scale class** puts the exponent, the row size and the column size into one number: how many bf16
steps the update is expected to be. A big update on a small weight is many steps, because small weights
have fine steps. Using one number instead of three keeps the number of contexts small, about 50.

```math
\text{class}_{ij} = \operatorname{round}\left( 2 \log_2 \frac{\text{row}_i \cdot \text{col}_j / \text{all}}{\text{step}(w_{ij})} \right)
```

$\text{all}$ is the RMS of all updates in the tensor, and $\text{step}(w)$ is the distance from $w$ to the
next bf16 value.

### Round 2: refining the scale class

| variant | SmolLM2 | Qwen |
|---|---|---|
| scale class, flipped, half-steps of $\log_2$ | 7.186 | 2.589 |
| whole or quarter steps instead | about the same | about the same |
| mean of $\lvert \Delta w \rvert$ instead of RMS | about the same | slightly worse |
| half-steps, with the top 2 raw bits moved into the symbol | **7.066** | **2.584** |
| a fitted curve (Laplace, logistic or Gaussian) per weight, no tables | 7.44 to 7.47 | 2.63 to 2.67 |

- A fitted curve needs no tables, but the real shape of the updates is not that curve, and the mismatch
  costs more than the tables.
- The sign effect is not weight decay pulling weights towards zero. A fit of $\Delta w = -\lambda w$ explains
  0.06% of the variance on SmolLM2.

### Round 3: predict the update instead of only describing it

Where a weight sits between its exponent's powers of two (its mantissa) was tried as extra context. It gave
nothing on either pair.

**Low-rank predictor.** The matrix of updates $\Delta w$ might be close to a matrix of low rank, which can
be stored as two thin matrices $A$ and $B$. A LoRA update is low rank by construction. So: compute the SVD
of $\Delta w$, keep the top $r$ directions, store them in bf16, and predict every fine-tuned weight as

```math
\hat w = \operatorname{bf16}\left( w_{\text{base}} + A B \right), \qquad A \text{ is } m \times r, \quad B \text{ is } r \times n
```

Then only the error of the prediction is coded, $d' = \text{ordered}(w_{\text{ft}}) - \text{ordered}(\hat w)$,
with the contexts from round 2. Storing $A$ and $B$ costs $16 r (m + n)$ bits.

| | SmolLM2 | Qwen |
|---|---|---|
| share of $\Delta w$ in the top 1, 4, 16, 64 directions | 23%, 49%, 79%, 95% | 25%, 59%, 93%, 96% |
| best rank and size | $r = 8$: 6.805 | $r = 16$: 1.438 (82% of weights predicted exactly) |

Both are below the bound, which assumed there is no prediction.

Rounding a float to bf16, to nearest with ties to even:

```python
def to_bf16(x):
    wide = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    return ((wide + 0x7FFF + ((wide >> 16) & 1)) >> 16).astype(np.uint16)
```

### Round 4: how precise do the factors need to be?

| variant | SmolLM2 | Qwen ($r = 16$) |
|---|---|---|
| factors in bf16 | 6.785 ($r = 12$) | 1.287 |
| factors in bf16, their exponent byte entropy-coded | **6.529** ($r = 16$) | **1.097** |
| refit $B$ after rounding $A$ | no change | no change |
| factors in fp32 | worse | worse |
| the real LoRA adapter: $\hat w = \operatorname{bf16}(w + 2 B_{\text{lora}} A_{\text{lora}})$ | not a LoRA | 100% exact |

The real adapter predicts every merged Qwen weight exactly. The SVD reaches only 82%, and fp32 factors do
not help. So the precision of the factors is not what is missing. The SVD is fitted to the updates after
they were rounded to bf16, and that rounding noise pulls the fit off.

### Round 5: find a low-rank update that agrees with every rounding

A fine-tuned weight is a rounded number. So it does not give the exact update, but it gives a range: all
values that round to this bf16 number. That range goes halfway to the bf16 neighbour on each side. The true
low-rank update has to lie inside the range of every weight.

```math
\ell_{ij} \le \Delta_{ij} \le h_{ij}, \qquad
\ell_{ij} = \tfrac12 \left( v_{ij}^- + v_{ij} \right) - w_{ij}, \qquad
h_{ij} = \tfrac12 \left( v_{ij} + v_{ij}^+ \right) - w_{ij}
```

$v_{ij}$ is the fine-tuned value, $v^-$ and $v^+$ are its bf16 neighbours, and $w_{ij}$ is the base weight.
To find such an update, repeat two steps: fit the best rank-$r$ matrix, then move every entry that falls
outside its range back to the nearest edge (clipping).

```python
def rounding_range(ft_bits):
    ord_ft = ordered(ft_bits)
    below, above = values(unordered(ord_ft - 1)), values(unordered(ord_ft + 1))
    return (values(ft_bits) + below) / 2, (values(ft_bits) + above) / 2
```

| rounds of fit and clip | Qwen, $r = 16$ | predicted exactly |
|---|---|---|
| 1 | 1.097 | 82.1% |
| 20 | 0.675 | 92.5% |
| 200 | 0.515 | 96.9% |

bf16 and fp32 factors predict the same share exactly, so bf16 factors stay. On SmolLM2 the ranges are tiny
compared to the updates, so clipping changes nothing. There, a higher rank costs more than it saves:
$r = 16$ gives 6.529, $r = 32$ gives 6.641, $r = 64$ gives 7.304.

### Round 6: a faster fit, and a context for near-ties

**Faster fit.** Instead of a full SVD in every round, one step of alternating least squares: solve for $A$
with $B$ fixed, then for $B$ with $A$ fixed.

```python
for _ in range(rounds):
    x = np.clip(left @ right, lo, hi)
    left = np.linalg.solve(right @ right.T, right @ x.T).T
    right = np.linalg.solve(left.T @ left, left.T @ x)
```

**Near-tie context.** A prediction is most likely wrong when $w + AB$ lands close to the halfway point
between two bf16 values, because then a small error rounds it the other way. So the distance from that
halfway point becomes extra context (8 bins), and $d'$ is flipped so that positive means "rounded the other
way".

| | SmolLM2, $r = 16$ | Qwen, $r = 16$ |
|---|---|---|
| plain SVD, no near-tie context | **6.435** | 1.161 |
| plain SVD, with near-tie context | 6.529 | 1.097 |
| fit and clip, 200 rounds (0.7 s) | 6.437 | 0.515 (96.9% exact) |
| fit and clip, 1000 rounds (2.3 s) | | 0.480 (98.0% exact) |
| fit and clip, 3000 rounds (6.1 s) | | **0.473** (98.3% exact) |

- The near-tie context helps Qwen (0.473 against 0.494 without it) and hurts SmolLM2, where it only adds
  contexts to learn. So it should be chosen per tensor.
- Best estimates at this point: SmolLM2 6.435 (2.49×), Qwen 0.473 (33.8×).

## 3. The codec

Code: `src/residual/codec.py`. Run on a model by `scripts/codec_model.py`. Tests: `tests/test_codec.py`.

It builds the best design from section 2. Every choice is made per tensor and stored in the output, so the
decoder needs nothing but the base tensor and the compressed words.

### Steps for one tensor

1. **Rank.** Compute the SVD of the update once. For each rank in 0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64 (up
   to a quarter of the smaller side), estimate the total size, and keep the cheapest rank.
2. **Fit and clip.** Refine the two factors with alternating least squares and clipping (round 6). Every
   100 rounds, check how many weights the factors predict exactly. Stop when that share grows by less than
   0.1 percentage points, or after 2000 rounds. Keep the refined factors only if they are estimated to be
   smaller.
3. **Predict.** $\hat w = \operatorname{bf16}(w + AB)$. The decoder must get exactly the same bits. A matrix
   product can add its terms in a different order on another machine, which can change the last bit of
   the sum. So the sum is built one rank at a time, in a fixed order:

   ```python
   x = values(base)
   for k in range(left.shape[1]):
       x += np.outer(values(left[:, k]), values(right[k]))
   ```

   Each step is one multiplication and one addition per element. IEEE 754 fixes the result of each one,
   so every machine gets the same sum.
4. **Choose the options** by the adaptive estimate, one at a time: row and column levels, or one level for
   the whole tensor; near-tie context on or off; flip the error by nothing, the base sign, or the side it was
   rounded to; $K$ from 4, 16, 64; top bits from 0, 1, 2.
5. **Code** everything into one rANS stream.

### Adaptive coding in blocks

The coder learns counts per context while it codes, so no tables are stored. Learning after every single
symbol would need a Python loop over millions of weights. Instead the counts are updated between blocks.
A block is 1/8 of the symbols before it, at least 64 and at most 16384. So no block is coded with counts
much older than itself.

rANS decodes the last thing written first. So the encoder writes the blocks from last to first. The counts a
block is coded with are all counts before it: the total counts minus this block and every later block.

```python
counts = total counts per (context, symbol)
for start, end in reversed(blocks(n)):
    counts -= counts of symbols start..end
    coder.encode_reverse(sym[start:end], CATEGORICAL, counts[ctx[start:end]] + alpha)
```

The decoder goes forwards: it decodes a block with the counts so far, then adds the block's counts. Both
sides compute the same probabilities from the same integer counts. constriction's `Categorical` model takes
one row of probabilities per symbol and rescales each row to sum to 1.

### Stream layout

In the order the decoder reads it:

| part | how it is coded |
|---|---|
| header: rank, $K$, top bits, near-tie flag, flip, $\alpha$, levels flag | 1 byte each |
| exponent bytes of both factors | adaptive, one context |
| sign and mantissa of both factors | 8 raw bits each |
| row and column error levels, or one level for the whole tensor | 1 byte each |
| error symbols | adaptive, one context per scale class (and near-tie bin) |
| raw low bits of large errors | raw, as many bits as needed |

Raw bits are coded with constriction's `Uniform` model of size $2^{\text{width}}$, which costs exactly
`width` bits, so everything lives in one stream.

### Tests

`tests/test_codec.py` checks round trips on made-up tensors: a LoRA-like update (the rank must be found),
a noisy full update, a vector, weights that cross zero or jump far, a single changed bit, the largest bf16
values, infinite and NaN weights with a predictor, and a vector that must use one level.

## 4. Testing and fixing the codec

In the order it happened.

### A bug: every weight in one context

The first run decoded correctly but was much larger than the estimate from section 2 on SmolLM2 (7.226
against about 6.44). `exponent()` returns unsigned 16-bit integers, so `exponent - 134` wrapped around to a
huge number, and every weight fell into the same clipped scale class. The coder still worked, only without
its main context. Widening to `int64` first fixed it: SmolLM2 6.460, Qwen 0.507 on layer 0 `q_proj`.

### Tried: fewer mantissa bits in the factors

After the fit, most of Qwen's size is the factors. Each prediction only has to land in the right rounding
range, so the factors might not need all 7 mantissa bits of bf16. Rounding them to fewer bits, on Qwen layer 0
`q_proj` with $r = 16$:

| mantissa bits | predicted exactly | error | factors | total |
|---|---|---|---|---|
| 7 (bf16) | 97.8% | 0.114 | 0.381 | 0.495 |
| 6 | 97.4% | 0.135 | 0.345 | **0.481** |
| 5 | 96.4% | 0.179 | 0.310 | 0.489 |
| 4 | 94.5% | 0.254 | 0.274 | 0.528 |
| 3 | 91.0% | 0.392 | 0.238 | 0.630 |

A small gain (3%) at 6 bits. Not added to the codec for now.

### Three layers of each model

All seven weight matrices of the first, a middle and the last layer of both models (51 tensors, 9 of them
unchanged Qwen biases). Every tensor decoded bit for bit. This run came before the two fixes below.

| | bound $H(d \mid \text{exp})$ | codec | ratio |
|---|---|---|---|
| SmolLM2, layers 0, 15, 29 | 7.007 | 6.925 | 2.31× |
| Qwen, layers 0, 12, 23 (changed tensors) | 4.118 | 0.383 | 41.8× |

- Qwen: the MLP matrices (4864 × 896) reach 42× to 53×, with 97% to 99% of weights predicted exactly. The
  small `k_proj` and `v_proj` (128 × 896) reach only 8.5×: their rank-16 factors alone cost about 1.5 bits
  per weight, because the matrix is small next to its factors.
- SmolLM2: layer 0 uses ranks 8 to 16 and beats the bound by 0.1 to 0.6 bits. Layers 15 and 29 choose
  rank 0, and some of their tensors end up 0.1 to 0.2 bits above the bound.

### Round 7: why the codec loses to the bound without a predictor

The bound pays nothing for learning its probabilities. The adaptive coder pays for every (context, symbol)
pair it has to learn: about 50 scale classes times up to 129 symbols. On a small tensor such as `k_proj`
(110,592 weights) that is a large cost. Coarser contexts were tried on rank-0 SmolLM2 tensors, each with its
best symbol split:

| tensor | bound | exponent only | scale class, half doublings | whole doublings | rows and exponent |
|---|---|---|---|---|---|
| layer 15 `q_proj` | 7.326 | 7.416 | **7.368** | 7.382 | 7.390 |
| layer 15 `k_proj` | 7.138 | 7.319 | **7.316** | 7.320 | 7.325 |
| layer 29 `q_proj` | 7.552 | 7.654 | **7.563** | 7.575 | 7.586 |
| layer 29 `k_proj` | 7.309 | 7.496 | **7.405** | 7.410 | 7.421 |

Coarser contexts do not help. The current scale class stays.

### Round 8: tried, shift-invariant symbols

A scale class mostly says how big $|d|$ is expected to be. Class 20 looks like class 18 with every value
doubled. So the idea was to divide by the expected size: store the bits below it raw, as if they were
uniform noise, and code only $q = d \gg s$. Then all large classes look alike and can share one or two
contexts, which cuts the learning cost.

```math
s = \max\left(0, \left\lfloor \tfrac{\text{class}}{2} \right\rfloor - k_0\right), \qquad
q = \left\lfloor d / 2^s \right\rfloor, \qquad \text{raw} = d - 2^s q
```

| tensor | current | $k_0 = 2$ | $k_0 = 4$ | $k_0 = 6$ |
|---|---|---|---|---|
| SmolLM2 layer 0 `q_proj` | **6.441** | 6.543 | 6.529 | 6.504 |
| SmolLM2 layer 15 `q_proj` | **7.368** | 7.604 | 7.596 | 7.531 |
| SmolLM2 layer 29 `gate_proj` | **7.283** | 7.505 | 7.497 | 7.431 |
| Qwen layer 0 `k_proj` | 1.827 | **1.814** | 1.822 | 1.826 |

Worse on SmolLM2 by 0.06 to 0.3 bits. The low bits are not uniform: the updates are sharply peaked, so the
RMS overstates the typical size, and bits below it still carry information. Not used.

### Fix: smaller blocks

The coded size was up to 0.05 bits above the adaptive estimate on small tensors. Blocks were 256 symbols
doubling up to 16384, and each block was coded with counts that did not include the block itself. Blocks of
1/8 of the symbols so far, from 64, close most of that gap:

| tensor | estimate | 256, doubling | 1/8, from 64 | 1/16, from 32 |
|---|---|---|---|---|
| SmolLM2 layer 15 `k_proj` | 7.316 | 7.340 | **7.321** | 7.319 |
| SmolLM2 layer 0 `q_proj` | 6.439 | 6.460 | **6.447** | 6.446 |
| Qwen layer 0 `k_proj` | 1.828 | 1.874 | **1.845** | 1.841 |
| Qwen layer 0 `q_proj` | 0.494 | 0.507 | **0.499** | 0.498 |

### Fix: one level for vectors

A norm weight is a vector of 576 values. One byte of level per row and per column cost almost 8 bits per
weight, and it coded to 11.8 bits per weight. Sending the levels is now an option: without it, one byte gives
the level of the whole tensor. The estimate picks whichever is smaller.

### Fix: infinite and NaN weights

A test with infinite and NaN weights crashed: the SVD fails on infinite or NaN updates. Those updates now
count as 0 in the SVD and the fit, which only look for a predictor and are never repeated by the decoder.
Infinite or NaN positions and levels also count as 0, since they are only contexts.

## 5. Whole models

`scripts/codec_model.py` on every tensor of both models, after all fixes above. Every tensor decoded bit
for bit (272 for SmolLM2, 290 for Qwen). Unchanged tensors cost nothing, as for the baselines, which were
measured the same way with `scripts/baselines.py`.

| | SmolLM2 (full fine-tune) | Qwen (merged LoRA) |
|---|---|---|
| zstd -19 | 1.29× | 1.30× |
| ZipNN | 1.50× | 1.50× |
| ZipNN delta | 1.85× | 3.57× |
| BitX | 1.75× | 3.64× |
| bound $H(d \mid \text{exp})$, changed tensors | 7.118 | 4.094 |
| codec, changed tensors | 7.124 (2.25×) | 0.362 (44.2×) |
| **codec, whole model** | **2.25×** | **61.1×** |

- Qwen: 17 times smaller than BitX. Of 494 million weights, 358 million are in changed tensors, and those
  cost 0.362 bits each.
- SmolLM2: 22% smaller than ZipNN delta, but only level with the bound. The low-rank predictor pays off in
  a few early layers. Elsewhere, including the embedding (28 million weights, 7.715 bits), the codec
  chooses rank 0 and pays about what it gains from its contexts in learning cost.
- Norm vectors still cost 5 to 10 bits per weight: 576 weights do not cover a 7-byte header and the
  learning. They are 0.03% of the weights.
