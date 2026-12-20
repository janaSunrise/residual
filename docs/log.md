# Experiment log

If I already have the base model, how much space do I need to store a fine-tune and
recover every weight exactly?

I tried two cases. SmolLM2 was fully fine-tuned with SFT and DPO. Qwen was fine-tuned
with a rank-16 LoRA, then merged. In both cases I started with just the base and
fine-tuned weights.

| Whole model  |   SmolLM2 |      Qwen |
| ------------ | --------: | --------: |
| zstd -19     |     1.29× |     1.30× |
| ZipNN        |     1.50× |     1.50× |
| ZipNN delta  |     1.85× |     3.57× |
| BitX         |     1.75× |     3.64× |
| **Residual** | **2.25×** | **61.1×** |

For most SmolLM2 tensors, it was enough to store how many bf16 steps each weight
moved. On Qwen, I could predict most of the merged weights from a low-rank update
and store just the factors and the corrections.

Every tensor matched the fine-tune bit for bit. I divided the original weight
size by the total compressed size, including per-tensor headers and excluding
the base model and file metadata. All methods that use the base skip identical
tensors.

## What changed during fine-tuning?

|                            | SmolLM2                             | Qwen                                    |
| -------------------------- | ----------------------------------- | --------------------------------------- |
| Base                       | HuggingFaceTB/SmolLM2-135M          | Qwen/Qwen2.5-0.5B-Instruct              |
| Fine-tune                  | HuggingFaceTB/SmolLM2-135M-Instruct | vindows/qwen2.5-0.5b-text-to-sql-merged |
| Weights                    | 134.5 million                       | 494.0 million                           |
| Identical weights          | 2.33%                               | 40.65%                                  |
| Entirely unchanged tensors | 0 of 272                            | 122 of 290                              |

An unchanged tensor is easy to skip. If only some weights stayed the same, the
decoder still needs to know which ones. I kept those weights in the measurements.

I tried two ways to describe each change. XOR tells me which bits flipped. The
signed distance $d$ tells me how many bf16 steps the weight moved. The
[bf16 mapping](../src/residual/bf16.py) puts the bit patterns in numerical order
so I can subtract their positions, even for negative weights.

```python
import numpy as np
from residual.bf16 import ordered, unordered

d = ordered(ft_bits) - ordered(base_bits)
rebuilt = unordered(ordered(base_bits) + d)
```

For example, the bf16 value just below 1.0 has bits `0x3f7f`. The bits for 1.0
are `0x3f80`. XOR gives `0x00ff` because eight bits flip, but the distance is
just $+1$. The mapping also keeps negative and positive zero distinct, so
$d=0$ means the bits match exactly.

The same update can move a small weight many more steps than a large one. The
decoder already knows the base weight's exponent, so I tried keeping a separate
histogram for each exponent.

| Estimated bits per weight in changed tensors |   SmolLM2 |      Qwen |
| -------------------------------------------- | --------: | --------: |
| XOR                                          |     8.135 |     5.260 |
| XOR, grouped by base exponent                |     7.510 |     4.781 |
| Signed distance                              |     7.757 |     4.788 |
| Signed distance, grouped by base exponent    | **7.172** | **4.258** |

[entropy.py](../scripts/entropy.py) pools the histograms across tensors. These
numbers give the entropy of each representation before paying to store or learn
the histograms. A raw bf16 weight takes 16 bits. Lower is better.

## Coding the distances

To speed up the next few experiments, I used the first layer's `q_proj` matrix
from each model (`model.layers.0.self_attn.q_proj.weight`). It’s 576 × 576 on
SmolLM2 and 896 × 896 on Qwen.

### How should I store large moves?

I started with [rANS](../scripts/rans_tensor.py) and one table per base exponent.
Giving every possible distance a slot would make the tables huge. Instead, I gave
small distances their own symbols and used an escape symbol for larger moves.

| Bits per weight                              |   SmolLM2 |      Qwen |
| -------------------------------------------- | --------: | --------: |
| Entropy of the distances given the exponent  |     7.018 |     2.768 |
| Store the full 16-bit weight after an escape |     8.623 |     2.976 |
| Group escapes by sign and bit length         |     7.448 |     2.853 |
| Include the leading bits in the group        |     7.429 |     2.853 |
| Reduce the precision of the tables           | **7.241** | **2.817** |

The largest improvement on SmolLM2 came from changing the escape. Take $d=-300$.
Its magnitude takes nine bits. Once the symbol says “negative, nine bits”, the
leading one is implied. Only eight bits remain to store.

Moving a few more bits into the symbol helped, but each extra bit doubled the
number of escape symbols. That worked better once I made the tables smaller.
I tried 1 to 16 bits per count and chose the cheapest combination of table and
data. SmolLM2 needed 6 bits per count and Qwen needed 11.

These totals include the measured rANS stream plus the calculated cost of the
tables and escape bits. Every variant decoded exactly.

### How small can the tables get?

I gave distances from $-K$ to $K$ their own symbols. With 32-bit counts, the
best cutoff for raw escapes was 64 on both tensors. Once I grouped escapes
by bit length, the best cutoff fell to 4 on SmolLM2 and 16 on Qwen.

To store a table in $P$ bits per count, I scaled its largest count to
$2^P-1$. A symbol that occurs even once needs a nonzero count or the coder
can't encode it.

```python
def quantize(counts: np.ndarray, bits: int) -> np.ndarray:
    largest = (1 << bits) - 1
    scaled = np.round(counts * largest / counts.max()).astype(np.int64)
    return np.where(counts > 0, np.maximum(scaled, 1), 0)
```

Rounding changes the probabilities. On Qwen, one symbol was so common
that rounding rare counts up to one took too much probability away from
it. That cost 0.149 bits per weight with 6-bit counts and less than 0.001
with 12-bit counts.

I could try every precision without encoding the tensor 16 times. For each
table, let $n_s$ be the actual count of symbol $s$, $q_s$ the rounded count
and $A$ the number of entries. The estimated cost of that table and its symbols is

```math
L(P) = A P + \sum_{s:n_s>0} n_s \log_2 \frac{\sum_j q_j}{q_s}.
```

I summed this over the exponent tables. The first term pays for storing the
counts. The second pays for coding the observed symbols with the rounded
probabilities. The raw escape bits are the same for every $P$, and the
choice of $P$ costs four bits. On these tensors the estimate was within
0.0003 bits per weight of the measured cost.

The best static tables were now only 0.223 bits per weight above the
distance entropy on SmolLM2 and 0.049 on Qwen. To do better I needed
to know more about each weight than its exponent.

### Can I predict how far a weight will move?

Some rows changed much more than others, especially on Qwen. I measured the
typical update in each row and column using the root mean square (RMS). Combining
those two numbers with the bf16 spacing gave me a rough estimate of the move
in steps.

```math
\text{expected steps}_{ij} =
\frac{\text{row RMS}_i \cdot \text{column RMS}_j}
     {\text{tensor RMS} \cdot \text{bf16 spacing}_{ij}}
```

I grouped similar estimates together, with two groups per doubling. I also tried
flipping the distance for negative base weights so that a positive distance
always meant moving away from zero.

### Comparing contexts fairly

A context is the information used to choose a probability table for a
weight. If I give each row its own table and ignore the cost of the tables,
the estimated size can only improve. In the extreme, a table per weight
would predict its single observation perfectly.

I switched to estimating what an adaptive coder would spend. Each context
starts with a small count $\alpha$ for each of its $A$ symbols. After seeing
$n_c$ weights in context $c$, of which $n_{c,s}$ had symbol $s$, the next
symbol gets probability

```math
p(s \mid c) = \frac{n_{c,s} + \alpha}{n_c + A\alpha}.
```

The first symbol in every context costs $\log_2 A$ bits. A context only
pays off if later symbols are predictable enough to recover that cost.

Multiplying these probabilities over a tensor gives the same result in any
order. Each occurrence of a symbol increments its numerator by one, and
each visit to a context increments the denominator by one. The gamma
function lets me evaluate those products from the final counts.

```math
L = \sum_c \left[ \log_2 \frac{\Gamma(n_c + \alpha A)}{\Gamma(\alpha A)}
  - \sum_s \log_2 \frac{\Gamma(n_{c,s} + \alpha)}{\Gamma(\alpha)} \right]
```

Here is the scoring logic from [codec.py](../src/residual/codec.py).
`sym` and `ctx` hold one symbol and one context index per weight.

```python
import math

ALPHAS = (0.5, 0.1, 0.02, 0.005)
LgammaFn = np.vectorize(math.lgamma)

def adaptive_cost(sym, ctx, n_sym, n_ctx):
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
```

`math.lgamma` uses natural logs, so dividing by $\log 2$ gives bits.
The function returns the lowest estimated bit count and the index of the
chosen $\alpha$. For these experiments I used $K=16$ and added the raw
escape bits and any information the decoder needed, including four bits
per row and column scale. The finished codec uses byte-sized scales.

### Which contexts helped?

| Estimated bits per weight         |   SmolLM2 |      Qwen |
| --------------------------------- | --------: | --------: |
| Base exponent alone               |     7.323 |     2.801 |
| Exponent and row size             |     7.299 |     2.628 |
| Exponent and column size          |     7.323 |     2.794 |
| Exponent and neighbouring weights |     7.322 |     2.702 |
| Expected steps                    |     7.268 |     2.594 |
| Expected steps with the sign flip |     7.186 |     2.589 |
| Also code the top two escape bits | **7.066** | **2.584** |

The sign flip helped SmolLM2 more. On Qwen, row size mattered most. Adding
the base mantissa did little on either model. Fitting a Gaussian, Laplace or
logistic distribution also cost more than learning the counts.

Changing from two groups per doubling to one or four made little difference.
I also checked whether weight decay explained the sign effect. Fitting
$\Delta w=-\lambda w$ explained only 0.06% of the update variance on this
SmolLM2 tensor.

## Predicting the update

So far I had only tried to predict the size of a move. Could I predict the
new weight itself?

I took the difference between the two weight matrices and used a singular value
decomposition (SVD) to approximate it with two smaller matrices, $A$ and $B$.

```math
\hat w = \operatorname{bf16}(w_{\text{base}} + AB)
```

For an $m \times n$ weight matrix, rank $r$ gives an $m \times r$ matrix
and an $r \times n$ matrix. Storing both in bf16 costs $16r(m+n)$ bits.
For Qwen's 896 × 896 matrix at rank 16, that's 0.571 bits per weight
before coding a single correction.

The SVD splits the update into directions and their strengths. I kept the
first $r$ directions and split each strength evenly between the factors
by multiplying both sides by its square root.

```python
from residual.codec import to_bf16, values

rank = 16
update = values(ft_bits) - values(base_bits)
u, s, vt = np.linalg.svd(update, full_matrices=False)
left = to_bf16(u[:, :rank] * np.sqrt(s[:rank]))
right = to_bf16(np.sqrt(s[:rank])[:, None] * vt[:rank])
```

Here `base_bits` and `ft_bits` are matrices of bf16 bit patterns.
`values` converts them to float64 for arithmetic. The first 16 directions
captured 79% of the update energy on SmolLM2 and 93% on Qwen.

The decoder needs both matrices and the distance from each prediction to the
actual fine-tuned weight. A higher rank can improve the prediction, but the
two matrices take up more space.

| Estimated bits per weight                           |         SmolLM2 |            Qwen |
| --------------------------------------------------- | --------------: | --------------: |
| Base alone                                          |           7.066 |           2.584 |
| SVD with raw bf16 factors                           |  6.805 (rank 8) | 1.438 (rank 16) |
| With compressed factor exponents and tuned contexts | 6.529 (rank 16) | 1.097 (rank 16) |

I tried fitting the right factor a second time after rounding the left one.
That barely changed the cost. Compressing the exponent bytes of the two
factors helped more. Their signs and seven mantissa bits still cost eight
raw bits per entry.

### Why did SVD miss 18% of the weights in Qwen's first `q_proj`?

I checked the original LoRA adapter separately. Adding its update to the base
and rounding to bf16 reproduced every merged weight exactly. My rank-16 SVD
predicted only 82% of this tensor exactly. Storing the factors in fp32 barely
changed that.

I was fitting the SVD to the update _after_ rounding. But a whole range of
updates would have rounded to the same weight. What if I let the fit use
any value in that range?

### Fitting the rounding intervals

For each target weight, I found the midpoint to each of its two bf16 neighbours.
Subtracting the base weight gave me a range of possible updates.

For example, suppose the base is 1.0 and the stored target is 1.0078125.
The neighbouring bf16 values are 1.0 and 1.015625. The midpoints are
1.00390625 and 1.01171875. An update of 0.005 or 0.010 would give the
same stored weight. SVD had been trying to hit 0.0078125 exactly.

For target $v$, neighbours $v^-$ and $v^+$, and base $w$, the two limits are

```math
\ell_{ij} \le \Delta_{ij} \le h_{ij}, \qquad
\ell_{ij} = \tfrac12 \left( v_{ij}^- + v_{ij} \right) - w_{ij}, \qquad
h_{ij} = \tfrac12 \left( v_{ij} + v_{ij}^+ \right) - w_{ij}
```

```python
def update_range(base_bits, ft_bits):
    pos = ordered(ft_bits)
    below = values(unordered(pos - 1))
    above = values(unordered(pos + 1))
    target = values(ft_bits)
    base = values(base_bits)
    return (below + target) / 2 - base, (target + above) / 2 - base
```

The fit allows both endpoints. At an exact midpoint, bf16 rounds to the
neighbour whose last bit is even. I check the rounded result again when
computing corrections, so landing on the wrong side of a tie costs bits
but still decodes correctly.

I started with the SVD and repeated two steps.

1. Clip each predicted update to its range.
2. Fit the low-rank matrices again using the clipped updates.

The first version ran a full SVD every round. Alternating least squares was
faster. I held one factor fixed, solved for the other, then swapped.

```python
rounds = 200
lo, hi = update_range(base_bits, ft_bits)
a, b = values(left), values(right)
ridge = 1e-12 * np.eye(rank)

for _ in range(rounds):
    x = np.clip(a @ b, lo, hi)
    gram = b @ b.T
    a = np.linalg.solve(gram + ridge * np.trace(gram), b @ x.T).T
    gram = a.T @ a
    b = np.linalg.solve(gram + ridge * np.trace(gram), a.T @ x)
```

Clipping puts the entries back in range but can increase the rank.
Solving for the factors brings the rank back down but can push entries
out of range again. The small diagonal term helps when the directions
are nearly dependent. Only the encoder does this work.

| Qwen, rank 16 | Predicted exactly | Estimated bits per weight |
| ------------- | ----------------: | ------------------------: |
| Initial SVD   |             82.1% |                     1.097 |
| 20 rounds     |             92.5% |                     0.675 |
| 200 rounds    |             96.9% |                     0.515 |
| 1,000 rounds  |             98.0% |                     0.480 |
| 3,000 rounds  |             98.3% |                 **0.473** |

Most of the gain came in the first 200 rounds. On this tensor, 200 rounds
took 0.7 seconds and 3,000 took 6.1 seconds.

### Where did the remaining errors occur?

A small error in the prediction matters most near a rounding boundary.
I kept track of where the unrounded prediction landed relative to the
bf16 value it rounded to.

```python
from residual.codec import step

x = values(base_bits) + values(to_bf16(a)) @ values(to_bf16(b))
pred = to_bf16(x)
offset = (x - values(pred)) / step(pred)
near = np.minimum((np.abs(offset) * 16).astype(np.int64), 7)
error = ordered(ft_bits) - ordered(pred)
flipped = np.where(offset < 0, -error, error)
```

This adds eight bins per scale group. The sign flip makes a positive
correction point towards the unrounded prediction. The decoder can work
out both the bin and the sign from the base and the stored factors.

| Estimated bits per weight at rank 16 |   SmolLM2 |      Qwen |
| ------------------------------------ | --------: | --------: |
| SVD alone                            | **6.435** |     1.161 |
| SVD with rounding bins               |     6.529 | **1.097** |

After 3,000 rounds on Qwen the bins still helped, reducing the estimate
from 0.494 to 0.473. On SmolLM2 the updates were large compared with the
rounding intervals. Even 200 rounds of fitting gave 6.437 bits per weight
without the extra bins, almost identical to plain SVD. The codec decides
per tensor whether to keep the fit and whether to use the bins.

## Building the codec

### Choosing the prediction

The [encoder](../src/residual/codec.py) computes one SVD and tries ranks
0, 1, 2, 4, 8, 12, 16, 24, 32, 48 and 64, up to a quarter of the smaller
dimension. Rank 0 uses the base directly. For each rank I add the estimated
cost of the factors, scales, corrections and header.

If a nonzero rank wins, I refine the factors. Every 100 rounds I check
what fraction of the weights the fit predicts exactly. I stop when that
fraction grows by less than 0.1 percentage points or after 2,000 rounds.
I keep the refined factors only if they lower the estimated cost.

### Getting the same prediction on both sides

During the search I can use a matrix multiply. For the final prediction
the decoder has to get exactly the same bits. Matrix multiplication can
sum terms in a different order on another machine. Even a tiny difference
can change which way a weight rounds.

Both sides start from the base and add one outer product at a time in
a fixed order. The final sum is rounded via float32 to bf16. Here I use
the refined factors, rounded to the same precision as the stored ones.

```python
def to_bf16(x: np.ndarray) -> np.ndarray:
    wide = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    return ((wide + 0x7FFF + ((wide >> 16) & 1)) >> 16).astype(np.uint16)

left, right = to_bf16(a), to_bf16(b)
x = values(base_bits)
for k in range(left.shape[1]):
    x += np.outer(values(left[:, k]), values(right[k]))
pred = to_bf16(x)
```

The addition of `0x7FFF` plus the last retained bit implements rounding
to nearest with ties to even for finite float32 inputs. I can now compute
the corrections from the same prediction that the decoder will use.

```python
error = ordered(ft_bits) - ordered(pred)
rebuilt = unordered(ordered(pred) + error)
```

The encoder then tries one choice at a time. It chooses between a single
scale and row and column scales, tries the rounding bins, then tests three
sign conventions. Finally it picks an escape cutoff of 4, 16 or 64 and
moves zero, one or two high bits into the escape symbol.

### Learning counts in reverse

The [rANS coder](entropy-coding.md) works like a stack. The last symbol
encoded comes out first. That leaves a problem for an adaptive coder.
The decoder knows the counts from earlier symbols, but the encoder has
to write the later symbols first.

I split the symbols into blocks. Suppose there are three blocks A, B and C.
I start with the counts for all three and subtract C. Now I can write C
using the counts from A and B, exactly what the decoder will have when it
gets there. I subtract B before writing B, then subtract A before writing A.

```python
from residual.codec import CATEGORICAL, blocks

def encode_adaptive(coder, sym, ctx, n_sym, n_ctx, alpha):
    counts = np.bincount(ctx * n_sym + sym, minlength=n_ctx * n_sym).reshape(n_ctx, n_sym)
    counts = counts.astype(np.float64)
    for start, end in reversed(blocks(sym.size)):
        part = ctx[start:end] * n_sym + sym[start:end]
        counts -= np.bincount(part, minlength=n_ctx * n_sym).reshape(n_ctx, n_sym)
        coder.encode_reverse(sym[start:end], CATEGORICAL, counts[ctx[start:end]] + alpha)


def decode_adaptive(coder, ctx, n_sym, n_ctx, alpha):
    counts = np.zeros((n_ctx, n_sym))
    sym = np.empty(ctx.size, dtype=np.int32)
    for start, end in blocks(ctx.size):
        sym[start:end] = coder.decode(CATEGORICAL, counts[ctx[start:end]] + alpha)
        part = ctx[start:end] * n_sym + sym[start:end]
        counts += np.bincount(part, minlength=n_ctx * n_sym).reshape(n_ctx, n_sym)
    return sym
```

`ctx` selects a table for each symbol. Adding `alpha` keeps every symbol
possible, even in the first block where all counts are zero. Counts stay
fixed within a block. This is why the actual stream can be a little larger
than the earlier estimate, which updates after each symbol.

### What goes into the stream?

Each changed tensor has one stream. The decoder already has the base
tensor and its shape. It reads the rest in this order.

| Field                                                                               | Encoding                                                  |
| ----------------------------------------------------------------------------------- | --------------------------------------------------------- |
| Rank, cutoff, top bits, rounding flag, sign choice, correction $\alpha$, scale flag | One byte each                                             |
| Exponents of the two factors, if present                                            | Separate adaptive counts per factor, $\alpha=0.5$         |
| Sign and mantissa of each factor entry                                              | Eight raw bits                                            |
| Error scales                                                                        | One byte per row and column, or one byte total            |
| Correction symbols                                                                  | Adaptive counts per scale group and optional rounding bin |
| Low bits of large corrections                                                       | As many raw bits as the symbol specifies                  |

For raw bits I use a uniform distribution over $2^b$ values. Each value
costs $b$ bits and stays in the same stream as the adaptive symbols.

### Where the estimates were off

- **Scale groups.** The first SmolLM2 run took 7.226 bits per weight. Subtracting
  from an unsigned exponent had put every weight in one group. Converting to a
  signed integer first brought it down to 6.460.
- **Block size.** The codec updates counts between blocks. Smaller blocks
  brought Qwen down from 0.507 to 0.499 bits per weight. Each block now holds
  one eighth of the symbols seen so far, with a minimum of 64 and a maximum
  of 16,384.
- **Small tensors.** Sending a scale per row and column cost almost eight bits
  per weight on a 576-element vector. Letting the encoder send one scale for
  the entire tensor also helped Qwen's `q_proj`, bringing it down to 0.475.

I compared three block schedules on the same tensors. The first started at
256 symbols and doubled each time. The other two used a fraction of the
symbols seen so far. All three stopped growing at 16,384 symbols.

| Tensor                    | Estimate | 256, doubling | 1/8, from 64 | 1/16, from 32 |
| ------------------------- | -------- | ------------- | ------------ | ------------- |
| SmolLM2 layer 15 `k_proj` | 7.316    | 7.340         | **7.321**    | 7.319         |
| SmolLM2 layer 0 `q_proj`  | 6.439    | 6.460         | **6.447**    | 6.446         |
| Qwen layer 0 `k_proj`     | 1.828    | 1.874         | **1.845**    | 1.841         |
| Qwen layer 0 `q_proj`     | 0.494    | 0.507         | **0.499**    | 0.498         |

The smallest blocks saved a few more bits but needed more count updates.
I kept the middle schedule. This comparison came before the option to send
one scale for the whole tensor, which is why the Qwen sizes below differ.

The [round-trip tests](../tests/test_codec.py) also caught a crash when
an update contained infinity or NaN. I now substitute zero for non-finite
updates during the SVD and fitting. The correction still uses the original
bit pattern, so even a NaN has to match bit for bit.

### What did each step actually save?

I ran the finished codec on the same two tensors with parts of the predictor
turned off. These are measured stream sizes, including the factors and headers.

| Bits per weight                     |   SmolLM2 |      Qwen |
| ----------------------------------- | --------: | --------: |
| Base alone                          |     7.076 |     2.601 |
| Rank-16 SVD                         | **6.447** |     1.107 |
| Rank-16 SVD with rounding intervals | **6.447** | **0.475** |

On Qwen, fitting the intervals saved 57% compared with SVD alone. It made
no difference on SmolLM2 here. All six runs reconstructed every bit.

## What else I tried

### Fewer bits per factor

After fitting, the factors accounted for about 77% of the estimated size of
Qwen's first `q_proj`. I tried rounding each factor to fewer mantissa bits.
Smaller factors cost less, but every extra prediction error needs a correction.

| Mantissa bits | Predicted exactly | Corrections | Factors | Total bits per weight |
| ------------- | ----------------- | ----------- | ------- | --------------------- |
| 7 (bf16)      | 97.8%             | 0.114       | 0.381   | 0.495                 |
| 6             | 97.4%             | 0.135       | 0.345   | **0.481**             |
| 5             | 96.4%             | 0.179       | 0.310   | 0.489                 |
| 4             | 94.5%             | 0.254       | 0.274   | 0.528                 |
| 3             | 91.0%             | 0.392       | 0.238   | 0.630                 |

Six bits saved about 3% in this estimate. With five bits the extra
corrections started eating into the savings. This experiment used the
earlier scale settings. The codec still stores all seven mantissa bits.

### Smaller tables on later layers

I checked seven weight matrices in each of three layers per model, plus
nine unchanged Qwen biases. All 51 tensors matched. This was an early
build, before smaller blocks and the single-scale option.

| Sample                                   | Distance entropy | Bits per weight | Ratio |
| ---------------------------------------- | ---------------- | --------------- | ----- |
| SmolLM2, layers 0, 15, 29                | 7.007            | 6.925           | 2.31× |
| Qwen, layers 0, 12, 23 (changed tensors) | 4.118            | 0.383           | 41.8× |

SmolLM2 chose ranks 8 to 16 in layer 0 and rank 0 in layers 15 and 29.
On some of the smaller matrices, learning about 50 scale groups cost
more than the groups saved. I tried merging groups by doubling the
spacing between them.

| SmolLM2           | Entropy | Exponent only | Two groups per doubling | One group per doubling | Row and exponent |
| ----------------- | ------- | ------------- | ----------------------- | ---------------------- | ---------------- |
| layer 15 `q_proj` | 7.326   | 7.416         | **7.368**               | 7.382                  | 7.390            |
| layer 15 `k_proj` | 7.138   | 7.319         | **7.316**               | 7.320                  | 7.325            |
| layer 29 `q_proj` | 7.552   | 7.654         | **7.563**               | 7.575                  | 7.586            |
| layer 29 `k_proj` | 7.309   | 7.496         | **7.405**               | 7.410                  | 7.421            |

Two groups per doubling still gave the lowest estimates on all four tensors.

### Can neighbouring groups share counts?

If typical distances in one group are twice as large as in another, dividing
by two might let them share a table. I tried shifting the signed distance
right by $s$ bits and storing the discarded bits raw. This is reversible,
including for negative distances. Here `scale_class` is twice the base-2
logarithm of the expected move in steps, rounded to an integer.

```python
k0 = 4
shift = np.maximum(0, scale_class // 2 - k0)
quotient = d >> shift
raw = d - (quotient << shift)
rebuilt_d = (quotient << shift) + raw
```

A larger $k_0$ leaves more bits in the quotient. I tried 2, 4 and 6.

| Estimated bits per weight    | No shift  | $k_0 = 2$ | $k_0 = 4$ | $k_0 = 6$ |
| ---------------------------- | --------- | --------- | --------- | --------- |
| SmolLM2 layer 0 `q_proj`     | **6.441** | 6.543     | 6.529     | 6.504     |
| SmolLM2 layer 15 `q_proj`    | **7.368** | 7.604     | 7.596     | 7.531     |
| SmolLM2 layer 29 `gate_proj` | **7.283** | 7.505     | 7.497     | 7.431     |
| Qwen layer 0 `k_proj`        | 1.827     | **1.814** | 1.822     | 1.826     |

Qwen's `k_proj` improved slightly, but every SmolLM2 tensor here got
larger. The RMS can be much larger than a typical move when a few weights
move a long way. Treating the low bits as uniform in those groups appears
to waste information. I kept the original symbols.

## Across the whole model

The [full run](../scripts/codec_model.py) used all layers, embeddings, biases
and norms. For comparison I recalculated the distance entropy separately for
each tensor, then averaged by weight count. This gives a lower estimate than
pooling all the histograms as I did at the start.

| Changed tensors only                                          | SmolLM2 |  Qwen |
| ------------------------------------------------------------- | ------: | ----: |
| Distance entropy by tensor and base exponent, bits per weight |   7.118 | 4.094 |
| Compressed bits per weight                                    |   7.124 | 0.362 |
| Compression ratio                                             |   2.25× | 44.2× |

**SmolLM2.** Low-rank prediction paid off in a few early layers. Most later
layers and the 28-million-weight embedding chose rank 0. Overall the codec
used about 18% fewer bytes than ZipNN delta, the best [baseline](../scripts/baselines.py)
on this pair.

**Qwen.** The large MLP matrices compressed particularly well. In the three
layers I sampled, they reached 42× to 53×. The much smaller key and value
projections reached about 8.5× because the factors took up a larger share
of the space.

About 358 million of Qwen's 494 million weights were in changed tensors.
Copying the rest from the base explains the difference between 44.2× on
changed tensors and 61.1× overall.

## What to try next

- **Refine a few ranks before choosing one.** On Qwen's first `k_proj`, the
  encoder picked rank 4 at 1.771 bits per weight. Rank 12 reached 1.650 after
  fitting. Check how often this happens and how much extra time it costs.
- **Spend fewer bits on the factors.** On Qwen's first `q_proj`, keeping six
  mantissa bits instead of seven saved about 3% in an early estimate. Measure
  the actual stream size across all layers, including the extra corrections.
- **Reuse counts across layers.** Try starting each projection with the
  counts learned from the same projection in the previous layer. Check
  whether the savings justify having to decode layers in order.
- **Try more fine-tunes.** Repeat the comparison on other full fine-tunes and
  merged LoRAs of different ranks. So far there's only one example of each.
