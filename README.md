<!-- starter-top:start -->
# Doubling the Batch Raises Muon's Best Learning Rate Only 1.2-1.5x

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** Does the best Muon learning rate grow linearly, as a square root, or slower with batch size at small scale, and does the answer move with width?

**Result:** When the batch doubles under Muon, the best learning rate should rise about 1.2x if the step count stays the same and about 1.5x if the token budget stays the same, far less than the linear rule's 2x.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/batch-lr-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/batch-lr-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/batch-lr-conf-starter
cd batch-lr-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each line can start the same day; most runs take under 10 s on a laptop (Apple GPU with `--device mps` for widths 128-256). The base sweep, width 128 at batch 64 and 100 steps:

`for v in 0.00538 0.00753 0.0105 0.0148 0.0207 0.0289; do python3 testbed/train.py --batch 64 --d 128 --heads 2 --layers 2 --sched cos --seq 64 --steps 100 --lr $v --out runs/ideas.jsonl; done`

**Past batch 64.** Rerun the base sweep with `--batch 128` and `--batch 256` (25 s per run at width 256, so split across machines). If the best value stops rising, the flattening seen at width 256 is a largest useful batch.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Doubling the Batch Raises Muon's Best Learning Rate Only 1.2-1.5x".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter. When the batch doubles under Muon, the best learning rate rises about 1.2x at a fixed step count (batch^0.27) and about 1.5x at a fixed token budget (batch^0.61), and less in wider models. 575 runs in 49 learning-rate sweeps, widths 16-256 (41k-2.1M parameters), trained on a laptop. Closest work: Shulgin et al. 2026 (arXiv:2603.15958).

## What is inside

| Path | What it is |
|---|---|
| `PAPER.md`, `PAPER.pdf` | The paper. `python3 paper/build_pdf.py "$PWD"` builds the two-column ICML PDF and `paper-conf/arxiv-source.tar.gz`. |
| `testbed/` | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, no biases, untied head); Muon on block matrices, Adam on embeddings, norms and head. Each run appends one JSON row. |
| `data/` | FineWeb-Edu token files with a 1,024-token BPE vocabulary, built by `testbed/prepare_data.py`. |
| `runs/new.jsonl` | The 130 runs made for this paper. |
| `runs/index_rows.jsonl` | Reused rows from earlier small-scale studies on the same model and data. |
| `runs/grids/` | The run grids that produced `runs/new.jsonl`. |
| `runs/spec.json` | What is swept, what is held fixed, the 5 published rules and the paper's claims. |
| `analysis/auto_analysis.py` | Best learning rate per sweep, fixed-step rule table (`runs/rules.json`), Figure 2. |
| `analysis/batch_views.py` | Both views of the batch, exponents per width, fixed-token rule table (`runs/batch_views.json`), Figure 1. |
| `baselines/README.md` | The 5 published rules and their scores. |
| `direction/` | `DIRECTION.md` (question and result), `IDEAS.md` (next experiments), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns 12 runs of the main sweeps and checks each loss against `grid.jsonl`. |

## Reproduce

```bash
pip install -r requirements-train.txt
python3 analysis/auto_analysis.py .     # rules.json, summary.json, figs/fig2_*.png
python3 analysis/batch_views.py .       # batch_views.json, figs/fig1_main.png
./reproduce.sh                          # 12 fresh runs checked against grid.jsonl
```

One run: `python3 testbed/train.py --d 128 --heads 2 --layers 2 --seq 64 --batch 8 --steps 100 --sched cos --lr 0.0105 --out runs/try.jsonl` (about 2 s on an M-series Mac).

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
