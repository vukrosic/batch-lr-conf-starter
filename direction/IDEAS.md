# Open questions

Each line can start the same day; most runs take under 10 s on a laptop (Apple GPU with `--device mps` for widths 128-256). The base sweep, width 128 at batch 64 and 100 steps:

`for v in 0.00538 0.00753 0.0105 0.0148 0.0207 0.0289; do python3 testbed/train.py --batch 64 --d 128 --heads 2 --layers 2 --sched cos --seq 64 --steps 100 --lr $v --out runs/ideas.jsonl; done`

1. **Past batch 64.** Rerun the base sweep with `--batch 128` and `--batch 256` (25 s per run at width 256, so split across machines). If the best value stops rising, the flattening seen at width 256 is a largest useful batch.
2. **Tuned momentum.** Sweep `--momentum` (0.8, 0.9, 0.95, 0.98) along with the learning rate at batch 4 and 32. Shulgin et al. predict that tuning momentum moves the fixed-token exponent toward 1; a shift of more than 0.15 confirms it.
3. **Width 512.** Repeat the fixed-token view at `--d 512 --heads 8` on a GPU. The exponent falling below 0.3 would confirm that wider models need less change.
4. **Longer runs.** The fixed-step view at 400 steps. A pooled exponent that moves by more than 0.05 means the batch term depends on run length.
5. **Another schedule.** Use `--sched wsd` for the fixed-token view. The same exponent would make the rule schedule-free.
6. **GPU check at 20M parameters.** The fixed-token rule table at the largest size the run bank allows; the square-root rule tying the fitted one is the result to check.
