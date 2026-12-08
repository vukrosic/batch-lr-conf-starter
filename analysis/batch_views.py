#!/usr/bin/env python3
"""Best Muon learning rate against batch size, per width, in two views.

    python3 analysis/batch_views.py .

Fixed steps: 100 steps, batch 2-64 (more batch = more tokens).
Fixed tokens: 51,200 training tokens, batch x steps = 800 (more batch = fewer steps).
Each point is the best learning rate of one sweep (lowest loss, refined by a parabola in log lr,
same as auto_analysis.py). The exponent is the least-squares slope of ln(best lr) on ln(batch).
Writes runs/batch_views.json and figs/fig1_main.png (custom Figure 1; auto_analysis leaves it alone).
"""
import json, math, os, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto_analysis as aa  # noqa: E402

TOKENS_BS = 800          # batch x steps at the fixed token budget (x 64 tokens per sequence = 51,200)
WIDTHS = [16, 24, 32, 48, 64, 128, 256]
HEADS = {16: 1, 24: 1, 32: 1, 48: 1, 64: 1, 128: 2, 256: 4}


def sweeps(pack):
    spec = json.load(open(os.path.join(pack, "runs", "spec.json")))
    spec = dict(spec, fix={k: v for k, v in spec["fix"].items() if k != "steps"})
    rows = aa.load_rows(pack, spec)
    g = defaultdict(dict)
    for r in rows:
        k = r["k"]
        if HEADS.get(k["d"]) != k["heads"]:
            continue
        key = (k["d"], k["steps"], k["batch"])
        lr = round(k["lr"], 6)
        if r["loss"] is None:
            g[key].setdefault(lr, None)
        elif g[key].get(lr) is None or r["loss"] < g[key][lr]:
            g[key][lr] = r["loss"]
    out = {}
    for key, d in g.items():
        if len(d) < 4:
            continue
        vals = sorted(d.items())
        best, edge, _ = aa.best_of(vals)
        out[key] = dict(best=best, edge=edge, n=len(vals), params=None,
                        loss_min=min(l for _, l in vals if l is not None),
                        curve=[(v, l) for v, l in vals if l is not None])
    return out


def slope(pts):
    x = np.log([p[0] for p in pts]); y = np.log([p[1] for p in pts])
    A = np.vstack([x, np.ones_like(x)]).T
    c, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    n = len(x)
    se = float(np.sqrt((np.sum((y - A @ c) ** 2) / (n - 2)) / np.sum((x - x.mean()) ** 2))) if n > 2 else None
    return float(c[0]), se


def pooled(view):
    """One slope of ln(best lr) on ln(batch) with one intercept per width."""
    ds = sorted(view)
    X, y = [], []
    for i, d in enumerate(ds):
        for b, l in zip(view[d]["batches"], view[d]["best_lr"]):
            X.append([math.log(b)] + [1.0 if j == i else 0.0 for j in range(len(ds))]); y.append(math.log(l))
    X, y = np.array(X), np.array(y)
    c = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ c
    se = math.sqrt(float(r @ r) / (len(y) - X.shape[1]) * float(np.linalg.pinv(X.T @ X)[0, 0]))
    return float(c[0]), se, len(y)


def main():
    pack = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
    sw = sweeps(pack)
    views = {"fixed_steps": {}, "fixed_tokens": {}}
    for d in WIDTHS:
        fs = sorted((b, s["best"]) for (dd, st, b), s in sw.items() if dd == d and st == 100 and s["edge"] is None)
        ft = sorted((b, s["best"]) for (dd, st, b), s in sw.items()
                    if dd == d and st * b == TOKENS_BS and s["edge"] is None)
        for name, pts in (("fixed_steps", fs), ("fixed_tokens", ft)):
            if len(pts) >= 3:
                e, se = slope(pts)
                views[name][d] = dict(exponent=round(e, 3), se=round(se, 3) if se else None,
                                      batches=[b for b, _ in pts], best_lr=[round(v, 5) for _, v in pts],
                                      per_doubling=round(2 ** e, 2))
    for name in list(views):
        es = [v["exponent"] for v in views[name].values()]
        ds = sorted(views[name])
        if len(ds) >= 3:
            wfit = slope([(d, math.exp(views[name][d]["exponent"])) for d in ds])  # exponent vs ln width
            views[name + "_summary"] = dict(widths=ds, mean_exponent=round(float(np.mean(es)), 3),
                                            min_exponent=min(es), max_exponent=max(es),
                                            exponent_vs_ln_width=round(wfit[0], 3),
                                            exponent_vs_ln_width_se=round(wfit[1], 3) if wfit[1] else None,
                                            mean_per_doubling=round(2 ** float(np.mean(es)), 2))
            pe, pse, n = pooled(views[name])
            views[name + "_summary"].update(pooled_exponent=round(pe, 3), pooled_se=round(pse, 3), pooled_n=n,
                                            pooled_per_doubling=round(2 ** pe, 2))
    # rule regret at fixed tokens, anchored at batch 8 x 100 steps of each width
    rules = {"linear": 1.0, "square root": 0.5, "no change": 0.0}
    fsm = views.get("fixed_tokens_summary")
    if fsm:
        rules[f"fitted power law ({fsm['pooled_exponent']:.2f})"] = fsm["pooled_exponent"]
    reg = {}
    for name, e in rules.items():
        rs, outside = [], 0
        for d in views["fixed_tokens"]:
            a = sw.get((d, 100, 8))
            if not a:
                continue
            for (dd, st, b), s in sw.items():
                if dd != d or st * b != TOKENS_BS or b == 8:
                    continue
                p = a["best"] * (b / 8) ** e
                l, out = aa.loss_at(s["curve"], p)
                rs.append(l - s["loss_min"]); outside += bool(out)
        reg[name] = dict(mean=round(float(np.mean(rs)), 4), n=len(rs), outside=outside)
    views["fixed_tokens_rules"] = reg
    views["sweeps"] = {f"d{d}_s{st}_b{b}": dict(best=round(s["best"], 5), edge=s["edge"], n=s["n"])
                       for (d, st, b), s in sorted(sw.items()) if d in WIDTHS}
    json.dump(views, open(os.path.join(pack, "runs", "batch_views.json"), "w"), indent=1)
    for name in ("fixed_steps", "fixed_tokens"):
        print(name, {d: (v["exponent"], v["se"], v["batches"]) for d, v in views[name].items()})
        print("  ", views.get(name + "_summary"))
    print("fixed-token rule regret:", reg)
    figure(pack, views)
    figure2(pack, views, sw)


def figure2(pack, views, sw):
    """Loss above each sweep's best per rule against batch: (a) fixed steps from runs/rules.json, (b) fixed tokens."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rules = json.load(open(os.path.join(pack, "runs", "rules.json")))
    cols = {"linear": "#c0392b", "square root": "#e67e22", "no change": "#2e86c1", "token horizon": "#8e44ad",
            "tuned-momentum theory": "#16a085"}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    a = ax[0]
    for ru in rules["rules"]:
        d = defaultdict(list)
        for p in ru["per_sweep"]:
            if not p["anchor"]:
                d[p["x"]].append(p["regret"])
        xs = sorted(d)
        fitted = ru["name"].startswith("fitted")
        lab = f"fitted, batch^{rules['slope']:.2f}" if fitted else ru["name"] + (" (batch^0.25)" if ru["name"].startswith("tuned") else "")
        a.plot(xs, [np.mean(d[x]) for x in xs], "--" if fitted else "-o", ms=3, lw=1.1,
               color="black" if fitted else cols.get(ru["name"], "grey"), label=lab)
    a.set_title("(a) fixed steps (100), 7 widths", fontsize=9, loc="left")
    a.set_ylabel("loss above sweep's best")
    a = ax[1]
    fsm = views.get("fixed_tokens_summary")
    for name, e, col, ls in (("linear", 1.0, cols["linear"], "-o"), ("square root", 0.5, cols["square root"], "-o"),
                             ("no change", 0.0, cols["no change"], "-o"),
                             (f"fitted, batch^{fsm['pooled_exponent']:.2f}", fsm["pooled_exponent"], "black", "--")):
        d = defaultdict(list)
        for w in views["fixed_tokens"]:
            an = sw.get((w, 100, 8))
            for (dd, st, b), s in sw.items():
                if an and dd == w and st * b == TOKENS_BS and b != 8:
                    d[b].append(aa.loss_at(s["curve"], an["best"] * (b / 8) ** e)[0] - s["loss_min"])
        xs = sorted(d)
        a.plot(xs, [np.mean(d[x]) for x in xs], ls, ms=3, lw=1.1, color=col, label=name)
    a.set_title("(b) fixed tokens (51,200), 4 widths", fontsize=9, loc="left")
    for a in ax:
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xticks([2, 4, 16, 32, 64]); a.set_xticklabels(["2", "4", "16", "32", "64"]); a.minorticks_off()
        a.set_xlabel("batch (anchor: batch 8)")
        a.legend(fontsize=5.8, frameon=False, loc="upper center", ncol=2)
    ax[0].set_ylim(0.002, 2.0)
    fig.tight_layout()
    fig.savefig(os.path.join(pack, "figs", "fig2_rules.png"), dpi=200)
    open(os.path.join(pack, "figs", "fig2_rules.custom"), "w").write("written by analysis/batch_views.py\n")


def figure(pack, views):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    cmap = matplotlib.colormaps["viridis"]
    a = ax[0]
    fs = views["fixed_steps"]
    ds = sorted(fs)
    for i, d in enumerate(ds):
        v = fs[d]
        ref = dict(zip(v["batches"], v["best_lr"])).get(8)
        if ref is None:
            continue
        a.plot(v["batches"], [x / ref for x in v["best_lr"]], "-o", ms=3, lw=1.1,
               color=cmap(i / max(len(ds) - 1, 1) * 0.9), label=f"width {d}")
    bx = np.array([2, 64.0])
    for e, ls, lab in ((1.0, "--", "linear (Goyal et al.)"), (0.5, ":", "square root (Malladi et al.)"),
                       (0.0, "-.", "no change (Shulgin et al.)")):
        a.plot(bx, (bx / 8) ** e, ls=ls, color="black", lw=1.0, label=lab)
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.2, 5)
    a.set_xticks([2, 4, 8, 16, 32, 64]); a.set_xticklabels(["2", "4", "8", "16", "32", "64"])
    a.set_yticks([0.25, 0.5, 1, 2, 4]); a.set_yticklabels(["0.25", "0.5", "1", "2", "4"]); a.minorticks_off()
    a.set_xlabel("batch (sequences of 64 tokens), 100 steps")
    a.set_ylabel("best lr / best lr at batch 8")
    a.set_title("(a) fixed steps: best lr against batch", fontsize=9, loc="left")
    a.legend(fontsize=5.4, frameon=False, ncol=2, loc="upper left")
    a = ax[1]
    for name, mk, col, lab in (("fixed_steps", "o", "#1f5fa8", "fixed steps (100)"),
                               ("fixed_tokens", "s", "#c0392b", "fixed tokens (51,200)")):
        v = views[name]; dd = sorted(v)
        a.errorbar(dd, [v[d]["exponent"] for d in dd], yerr=[v[d]["se"] or 0 for d in dd], fmt=mk + "-",
                   ms=4, lw=1.1, capsize=2, color=col, label=lab)
    for e, ls, lab in ((1.0, "--", "linear"), (0.5, ":", "square root"), (0.0, "-.", "no change")):
        a.axhline(e, ls=ls, color="black", lw=1.0)
        a.text(290, e + 0.02, lab, fontsize=6, va="bottom")
    a.set_xscale("log"); a.set_xlim(13, 520); a.set_ylim(-0.15, 1.38)
    a.set_xticks([16, 32, 64, 128, 256]); a.set_xticklabels(["16", "32", "64", "128", "256"]); a.minorticks_off()
    a.set_xlabel("model width")
    a.set_ylabel("batch exponent of best lr")
    a.set_title("(b) exponent against width", fontsize=9, loc="left")
    a.legend(fontsize=6, frameon=False, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(pack, "figs", "fig1_main.png"), dpi=200)
    open(os.path.join(pack, "figs", "fig1_main.custom"), "w").write("written by analysis/batch_views.py\n")


if __name__ == "__main__":
    main()
