# Research direction

- Question (one sentence): Does the best Muon learning rate grow linearly, as a square root, or slower with batch size at small scale, and does the answer move with width?
- One-sentence result: When the batch doubles under Muon, the best learning rate should rise about 1.2x if the step count stays the same and about 1.5x if the token budget stays the same, far less than the linear rule's 2x.
- Findings (numbers, runs, how they were checked): 575 runs (130 new, 445 reused) in 49 learning-rate sweeps, widths 16-256 (41k-2.1M parameters), 2 layers, batch 2-64.
  - Fixed steps (100): pooled exponent 0.27 ± 0.02 over 36 sweeps, 0.20-0.39 per width. Mean loss above best: linear 0.064, square root 0.018, no change 0.020, token horizon 0.068, batch^0.25 (tuned-momentum theory) 0.008, fitted 0.008.
  - Fixed tokens (51,200, batch x steps = 800): pooled exponent 0.61 ± 0.05 over 17 sweeps. Mean loss above best: linear 0.113, square root 0.028, no change 0.091, fitted 0.031.
  - Width: fixed-token exponent 0.71 (width 32), 0.67 (64), 0.59 (128), 0.38 (256); fixed-step exponent falls about 0.04 per doubling of width.
  - Checked by: `python3 analysis/auto_analysis.py .` (rule table, Figure 2) and `python3 analysis/batch_views.py .` (both views, Figure 1, `runs/batch_views.json`).
- Who it is for (one sentence): Anyone who changes the batch of a small Muon run and needs a new learning rate without a fresh sweep.
- What is not shown yet: a GPU check, sizes above 2.1M parameters, batch above 64, momentum tuned per batch, other schedules and data.
