# Doubling the Batch Raises Muon's Best Learning Rate Only 1.2-1.5x

## Abstract

When the batch doubles under Muon, the best learning rate should rise by far less than double: about 1.2x if the number of steps stays the same, and about 1.5x if the number of training tokens stays the same. The usual linear rule overshoots in both cases, and the square-root rule overshoots when the step count is fixed. We swept the learning rate at many batch sizes in small models of seven widths and fit how the best rate moves with batch. The closest work, Shulgin et al. (2026), derives batch rules from optimization theory that covers Muon, but runs no Muon experiment. Its rule for fixed momentum fits the fixed-token case and misses the fixed-step case, where the best rate still grows with batch; its rule for tuned momentum does the reverse. Wider models need a smaller change. All models are small (41k-2.1M parameters), runs are short and trained on a laptop, and nothing is checked on a datacenter GPU.

![](figs/fig1_main.png)

**Figure 1.** The best learning rate rises much more slowly than the batch, and more slowly in wider models. (a) Best learning rate at 100 steps against the batch (number of 64-token sequences per step), divided by its value at batch 8, one line per model width (width = size of the hidden vector). Black lines: what the linear, square-root and no-change rules predict from batch 8. (b) The batch exponent, the slope of log best learning rate against log batch, at each width (error bars: one standard error). Blue: fixed step count (100 steps, so a bigger batch also means more tokens). Red: fixed token budget (51,200 tokens, so a bigger batch means fewer steps). Each point in (a) is the best of one learning-rate sweep of 4-16 values.

## 1 Introduction

When a run moves to a bigger batch, its learning rate has to move too. A sweep costs many runs, so people use a rule. The common rules come from other optimizers. For SGD, Goyal et al. (2017) double the learning rate when the batch doubles (the linear rule). For Adam, Malladi et al. (2022) raise it by the square root of the batch change, 1.41x per doubling.

Muon (Jordan et al., 2024) is now used for the hidden matrices of many language models. It replaces each matrix's update by an orthogonal matrix of fixed size, so a less noisy gradient does not make the step longer. That gives a reason to expect a different rule. Shulgin et al. (2026) derive one from theory that covers Muon. With fixed momentum, the best learning rate depends only on the step count K, as K^-1/2: at a fixed step count, the batch does not matter. With momentum tuned for each setting, the rule is lr ∝ batch · tokens^-3/4. They test it only on an Adam model.

"Double the batch" means two different things in practice. With the step count fixed, the run sees twice the tokens. With the token budget fixed, it takes half the steps. We measure both, at widths 16 to 256, and find:

1. **The linear rule is wrong under Muon.** Doubling the learning rate with the batch costs 0.064 loss on average at a fixed step count and 0.113 at a fixed token budget (Sections 3.1 and 3.2).
2. **At a fixed step count the best learning rate grows as batch^0.27**, 1.21x per doubling. The theory's fixed-momentum rule (no change) costs 2.5x the loss of a fitted rule; its tuned-momentum rule, which here reads batch^0.25, ties it (Section 3.1).
3. **At a fixed token budget it grows as batch^0.61**, 1.53x per doubling. The square-root rule, which is also what the fixed-momentum theory predicts here, ties the fitted rule (Section 3.2).
4. **Both exponents shrink as the model gets wider.** At a fixed token budget the exponent falls from 0.71 at width 32 to 0.38 at width 256 (Section 3.3).

Who it is for: anyone who changes the batch of a small Muon run and needs a new learning rate without a fresh sweep.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains, with the same peak learning rate. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens and 64-token sequences. All models have 2 layers; widths 16, 24, 32, 48, 64, 128 and 256 give 41k to 2.1M parameters. Widths up to 64 use one attention head, wider models use heads of size 64. The schedule is cosine with a 5% warmup.

**Two views of the batch.** *Fixed steps:* 100 steps at batch 2-64, so 12,800 to 409,600 training tokens, at all 7 widths. *Fixed tokens:* batch × steps = 800, so 51,200 tokens, at batch 2-32 (400 down to 25 steps), at widths 32, 64, 128 and 256.

**Runs.** 575 runs in 49 learning-rate sweeps, each with 4-16 values spaced 1.4x apart. 130 runs are new for this paper; the other 445 come from earlier small-scale studies on the same model, code and data. New runs used a laptop GPU (Apple M-series) and older ones its CPU; one older run rerun on the GPU matched to 0.0007 loss. No sweep has its best at the edge of its range.

**Best learning rate.** For each sweep we take the value with the lowest validation loss and refine it with a parabola in log learning rate through it and its two neighbours. The batch exponent at one width is the least-squares slope of log best learning rate against log batch. A pooled exponent uses one slope and one intercept per width.

**Scoring a rule.** Each rule sets the learning rate at every batch, starting from the best value of the batch 8, 100-step sweep at the same width. Its score is the validation loss at that value (linear in log learning rate between swept points) minus the sweep's lowest loss; lower is better. A value outside the swept range is scored at the nearest swept value and marked ≥, a lower bound.

## 3 Results

### 3.1 Fixed step count: batch^0.27

At 100 steps the best learning rate rises with batch at every width (Figure 1a), but slowly. The pooled exponent over 36 sweeps is 0.27 ± 0.02, so each doubling of the batch multiplies the best learning rate by 1.21. Per width it ranges from 0.20 to 0.39.

| Rule for the learning rate | 2 | 4 | 16 | 32 | 64 | Mean |
|---|---|---|---|---|---|---|
| linear (Goyal et al. 2017) | ≥0.089 | 0.061 | 0.032 | ≥0.057 | ≥0.094 | 0.064 |
| square root (Malladi et al. 2022) | 0.013 | 0.010 | 0.012 | 0.021 | 0.037 | 0.018 |
| no change (Shulgin et al. 2026, fixed momentum) | 0.051 | 0.026 | 0.009 | 0.011 | 0.013 | 0.020 |
| token horizon (Bjorck et al. 2024) | 0.133 | 0.053 | 0.027 | 0.058 | ≥0.099 | 0.068 |
| batch^0.25 (Shulgin et al. 2026, tuned momentum) | 0.018 | 0.006 | 0.006 | 0.008 | 0.006 | 0.008 |
| fitted, batch^0.27 | 0.017 | 0.005 | 0.006 | 0.008 | 0.008 | 0.008 |

**Table 1.** At a fixed step count, the linear and token-horizon rules give up 8x the loss of a batch^0.25-0.27 rule. Loss above each sweep's best when a rule sets the learning rate from the batch 8 sweep of the same width. Columns are batch sizes, averaged over the widths that have that batch; the mean is over all non-anchor sweeps. ≥ marks a value outside the swept range, so the true loss is higher. Differences below about 0.002 are within the resolution of the 1.4x grid.

The token-horizon rule comes from Adam runs where the best learning rate falls as tokens^-0.32 (Bjorck et al., 2024). At a fixed step count more batch means more tokens, so it predicts a lower learning rate. Under Muon the best rate goes up, so this rule does worse than not moving the rate at all. The square-root rule is too steep: it loses most at batch 64. The no-change rule loses most at small batch, where the rise is steepest (Figure 2).

![](figs/fig2_rules.png)

**Figure 2.** A rule with the right exponent stays near the best at every batch; the linear rule loses most at large batch in both views. Loss above each sweep's best when each rule sets the learning rate from the batch 8, 100-step sweep of the same width, averaged over widths. (a) Fixed step count (100 steps), the rules of Table 1. (b) Fixed token budget (51,200 tokens), the rules of Table 2; batch 2 has only width 32. Dashed: the fitted power law of each view.

### 3.2 Fixed token budget: batch^0.61

At 51,200 tokens a bigger batch means fewer steps, and the best learning rate rises faster: the pooled exponent over 17 sweeps is 0.61 ± 0.05, or 1.53x per doubling (Figure 1b, red). This is still well short of the linear rule.

| Rule for the learning rate | Exponent | Mean loss above best |
|---|---|---|
| linear (Goyal et al. 2017); also Shulgin et al. 2026, tuned momentum | 1 | 0.113 |
| square root (Malladi et al. 2022); also Shulgin et al. 2026, fixed momentum | 0.5 | 0.028 |
| no change; also the token horizon rule (Bjorck et al. 2024) | 0 | 0.091 |
| fitted | 0.61 | 0.031 |

**Table 2.** At a fixed token budget, the square-root rule ties the fitted rule; the linear and no-change rules give up 3-4x more. Mean over 13 sweeps at widths 32-256, each rule anchored at the batch 8, 100-step sweep of the same width.

The linear rule is close only at batch 2, measured at width 32 alone, where that width's exponent is steepest (Figure 2b).

The two views agree with each other. Going from fixed steps to fixed tokens adds the effect of halving the step count each time the batch doubles. The gap between the two exponents, 0.61 - 0.27 = 0.34, is the rate at which the best learning rate falls with step count, close to the step exponent of 0.33 we measured earlier on the same model.

So neither form of the theory covers both views. With fixed momentum, as in all our runs, it predicts the fixed-token exponent (0.5) and misses the batch term at fixed steps. With tuned momentum it predicts the fixed-step exponent (0.25) and overshoots at fixed tokens (1).

### 3.3 Wider models need less

Both exponents fall with width (Figure 1b). At a fixed token budget the exponent is 0.71 ± 0.08 at width 32, 0.67 ± 0.03 at 64, 0.59 ± 0.04 at 128 and 0.38 ± 0.11 at 256, about 0.1 lower per doubling of width. At a fixed step count it falls from 0.39 at width 16 to 0.20-0.25 at widths 64-256, about 0.04 lower per doubling. At width 256 most of the drop comes from batches above 8: from batch 8 to 32 its best learning rate at a fixed token budget moves only from 0.0091 to 0.0119.

For a model trainer this means a rule tuned on a narrow model overshoots on a wider one. At width 256 a doubling of the batch at a fixed token budget calls for about 1.3x the learning rate, not the 1.6x of width 32.

## 4 Related work

**Closest.** Shulgin et al. (2026) derive learning rate, batch and momentum rules for optimizers built on a linear minimization oracle, which covers Muon, and check them qualitatively on an Adam model. We measure their two batch predictions under Muon in two views of the batch and across width.

**Batch rules for other optimizers.** Goyal et al. (2017) give the linear rule for SGD; Malladi et al. (2022) derive the square-root rule for Adam from stochastic differential equations. Li et al. (2024) find that for Adam the best learning rate first rises with batch and then falls; in our range the Muon curve rises at every width, but flattens above batch 8 at width 256.

**Learning rate and training length.** Bjorck et al. (2024) fit the best Adam learning rate as a power of the token count with the batch held fixed. Under Muon a token count alone cannot carry the trend, because at a fixed step count more tokens raise the best rate.

**Muon at scale.** Liu et al. (2025) scale Muon's update to match Adam's size so one learning rate serves both groups; we use that scaling. Essential AI (2025) show Muon keeps its data efficiency at large batch with the learning rate tuned per setting, without a fitted rule. McCandlish et al. (2018) and Zhang et al. (2024) relate the largest useful batch to the gradient noise scale and to data size; the flattening at width 256 may mark that batch, which we do not measure.

## 5 Limits and open questions

All models are small: 2 layers, 41k-2.1M parameters, runs of 25-400 steps on a laptop, no datacenter GPU check and nothing at 20M parameters. The batch spans 2-64 at fixed steps and 2-32 at fixed tokens; the exponents may change beyond that, as the flattening at width 256 hints. The fixed-token view has 4 widths and 4-5 batches each, so its exponents carry standard errors of 0.03-0.11. Each best learning rate comes from one sweep on a 1.4x grid, refined by a parabola. Head count changes with width (one head up to width 64, heads of size 64 above). Momentum is fixed at 0.95, so the tuned-momentum theory is compared only through its formula. Open questions are listed with the code.

## References

- Bjorck, J., Benhaim, A., Chaudhary, V., Wei, F., and Song, X. Scaling optimal LR across token horizons. ICLR 2025. arXiv:2409.19913.
- Essential AI. Practical efficiency of Muon for pretraining. arXiv:2505.02222, 2025.
- Goyal, P., Dollár, P., Girshick, R., Noordhuis, P., Wesolowski, L., Kyrola, A., Tulloch, A., Jia, Y., and He, K. Accurate, large minibatch SGD: Training ImageNet in 1 hour. arXiv:1706.02677, 2017.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Li, S., Zhao, P., Zhang, H., Sun, X., Wu, H., Jiao, D., Wang, W., Liu, C., Fang, Z., Xue, J., Tao, Y., Cui, B., and Wang, D. Surge phenomenon in optimal learning rate and batch size scaling. NeurIPS 2024. arXiv:2405.14578.
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Malladi, S., Lyu, K., Panigrahi, A., and Arora, S. On the SDEs and scaling rules for adaptive gradient algorithms. NeurIPS 2022. arXiv:2205.10287.
- McCandlish, S., Kaplan, J., Amodei, D., and OpenAI Dota Team. An empirical model of large-batch training. arXiv:1812.06162, 2018.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Shulgin, E., von Rütte, D., Zhang, T., Ajroldi, N., Schölkopf, B., and Orvieto, A. Deriving hyperparameter scaling laws via modern optimization theory. arXiv:2603.15958, 2026.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Zhang, H., Morwani, D., Vyas, N., Wu, J., Zou, D., Ghai, U., Foster, D., and Kakade, S. How does critical batch size scale in pre-training? arXiv:2410.21676, 2024.
