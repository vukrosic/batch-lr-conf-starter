# Baselines: published rules for the learning rate against the batch size

Score on this pack's test: loss above each sweep's best (validation loss) when the learning rate is set by the rule from the batch 8, 100-step sweep of the same width. Lower is better. The score column is the fixed-step view (100 steps, batch 2-64, 29 sweeps at 7 widths); `python3 analysis/auto_analysis.py .` recomputes it into `runs/rules.json`. At a fixed token budget (51,200 tokens, 13 sweeps at 4 widths) the scores are linear 0.113, square root 0.028, no change and token horizon 0.091, tuned-momentum theory (exponent 1 there) 0.113, fitted batch^0.61 0.031; `python3 analysis/batch_views.py .` writes them to `runs/batch_views.json`.

| # | Method or rule | Source | What it predicts | How to score it here | Score (mean loss above best) |
|---|---|---|---|---|---|
| 1 | linear | Goyal et al. 2017 (arXiv:1706.02677) | `A*x/x0` | rule 1 in runs/spec.json | 0.064 |
| 2 | square root | Malladi et al. 2022 (arXiv:2205.10287) | `A*(x/x0)**0.5` | rule 2 in runs/spec.json | 0.018 |
| 3 | no change | Shulgin et al. 2026 (arXiv:2603.15958) | `A` | rule 3 in runs/spec.json | 0.020 |
| 4 | token horizon | Bjorck et al. 2024 (arXiv:2409.19913) | `A*(x/x0)**-0.32` | rule 4 in runs/spec.json | 0.068 |
| 5 | tuned-momentum theory | Shulgin et al. 2026 (arXiv:2603.15958) | `A*(x/x0)**0.25` | rule 5 in runs/spec.json | 0.008 |
| | fitted power law: best ∝ batch^0.27 (this pack, extra row) | runs/rules.json | `A * (x / x0) ** 0.270` | fitted on non-held-out sweeps | 0.008 |

In `predict`, A is the anchor sweep's best value, a_<knob> its settings, x and x0 the axis value of the sweep and of the anchor.
