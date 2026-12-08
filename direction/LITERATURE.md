# Closest published work

Closest paper: Shulgin, von Rütte, Zhang, Ajroldi, Schölkopf & Orvieto 2026, arXiv 2603.15958: optimization theory for optimizers built on a linear minimization oracle (which covers Muon). With fixed momentum it predicts the best learning rate does not depend on batch at a fixed step count; no Muon experiment.

## Verdict: PARTLY KNOWN

- Known for other optimizers: linear scaling for SGD (Goyal et al. 2017, arXiv 1706.02677), the square-root rule for Adam (Malladi et al. 2022, arXiv 2205.10287), and the rise-then-fall "surge" of the best learning rate with batch for Adam (Li et al. 2024, arXiv 2405.14578).
- Known for Muon: theory says no batch term at fixed steps (Shulgin et al. 2026). The sibling starter `best-lr-vs-length-starter` measured a pooled batch exponent of +0.27 across many models with each model's level removed, and did not ask whether it moves with width.
- Not known: the batch exponent of the best Muon learning rate measured per width on one grid, and whether the linear, square-root or no-change rule fits at each width.

| Paper | What it does | How this starter differs |
|---|---|---|
| Shulgin et al. 2026, arXiv 2603.15958 | LMO theory covering Muon: best lr independent of batch at fixed steps (fixed momentum); η ∝ b with tuned momentum | Measures the batch term under Muon at 5 widths |
| Malladi et al. 2022, arXiv 2205.10287 | Square-root lr rule for Adam from SDEs | Tests the square-root rule under Muon at each width |
| Goyal et al. 2017, arXiv 1706.02677 | Linear lr rule for SGD with large batches | Tests the linear rule under Muon |
| Li et al. 2024, arXiv 2405.14578 | For Adam the best lr rises then falls with batch ("surge") | Checks whether Muon's curve bends over at the batches reached here |
| Liu et al. 2025, arXiv 2502.16982 | Muon update scaled to match Adam's size so Adam's lr carries over | Used as is; says nothing on batch |
| Essential AI 2025, arXiv 2505.02222 | Muon keeps data efficiency at large batch; lr tuned per setting | No fitted batch exponent |
| Zhang et al. 2024, arXiv 2410.21676 | Critical batch grows with data, not model size (Adam) | The batch where the lr stops rising is checked against width |

Gap this starter takes: the batch exponent of the best Muon learning rate at fixed steps, measured per width from 16 to 256 on one grid, tested against the linear, square-root and no-change rules.
