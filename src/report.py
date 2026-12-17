"""Tables (CSV) and figures (PNG) used in the report; summary.json holds every number."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .utils import save_json

FIGS = lambda: C.RESULTS / "figs"
TABS = lambda: C.RESULTS / "tables"


def _save(fig, name):
    FIGS().mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(FIGS() / name, dpi=200); plt.close(fig)


def fig_auc_per_valve(ps, methods):
    g = ps[ps.run == "R1"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.8 / len(methods)
    x = np.arange(len(C.VALVES))
    for i, m in enumerate(methods):
        h = g[g.method == m].groupby("valve").auc
        mu, sd = h.mean().reindex(C.VALVES), h.std().reindex(C.VALVES)
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, mu, w, yerr=sd, capsize=2, label=m)
    ax.axhline(0.5, color="grey", lw=0.8, ls=":")
    ax.set_xticks(x, C.VALVES); ax.set_ylabel("test AUC"); ax.set_ylim(0.3, 1.0)
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    _save(fig, "fig_auc_per_valve.png")


def fig_deltas(hyp):
    items = [("H1 ΔAUC IDNN-R − S-B", hyp["H1"])]
    for ss, h in hyp.get("H1_splits", {}).items():
        items.append(("H1 split seed %s" % ss, h))
    items += [("H2 ΔpAUC IDNN-R − S-B", hyp["H2"]), ("Ablation I1: S-B+I1 − S-B", hyp["ablation_I1"]),
              ("Ablation I2: S-B+I2 − S-B", hyp["ablation_I2"])]
    if "H4_I3" in hyp:
        items.append(("H4 ΔAUC IDNN-R+I3 − IDNN-R", hyp["H4_I3"]))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(items) + 1))
    for i, (name, h) in enumerate(items[::-1]):
        ax.errorbar(h["estimate"], i, xerr=[[h["estimate"] - h["ci_low"]], [h["ci_high"] - h["estimate"]]], fmt="o", capsize=3, color="C0")
    ax.set_yticks(range(len(items)), [n for n, _ in items[::-1]])
    ax.axvline(0, color="grey", lw=0.8); ax.axvline(0.03, color="C3", lw=0.8, ls="--")
    ax.set_xlabel("difference (95 % block-bootstrap CI); dashed line = 0.03 required by H1/H2")
    _save(fig, "fig_deltas_ci.png")


def fig_q(qdf):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for i2, h in qdf.groupby("I2"):
        m = h.groupby("q").val_auc.mean()
        ax.plot(m.index, m.values, "o-", label="with I2" if i2 else "without I2")
    ax.set_xscale("log"); ax.set_xlabel("q (share of frames kept)"); ax.set_ylabel("mean validation AUC")
    ax.legend()
    _save(fig, "fig_q_tuning.png")


def fig_training(train_log):
    tl = pd.DataFrame(train_log)
    h = tl[(tl.stage == "R1") & (tl.method == "S-B") & (tl.valve == C.VALVES[0]) & (tl.seed == C.SEEDS[0])]
    if h.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(h.epoch, h.train_loss, label="training loss"); ax.plot(h.epoch, h.val_loss, label="validation loss")
    best = h.epoch[h.val_loss.idxmin()]
    ax.axvline(best, color="grey", ls=":", lw=1)
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE (standardised log-mel)"); ax.legend()
    ax.set_title("S-B, %s, seed %d (best epoch %d)" % (C.VALVES[0], C.SEEDS[0], best), fontsize=9)
    _save(fig, "fig_training_curves.png")


def fig_leakage(leak):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(C.VALVES))
    for k, (name, d) in enumerate(leak.items()):
        ax.plot(x + 0.1 * k, [d["block_per_valve"][v] for v in C.VALVES], "o", color="C%d" % k, label="%s block split" % name)
        ax.plot(x + 0.1 * k, [d["random_per_valve"][v] for v in C.VALVES], "s", mfc="none", color="C%d" % k, label="%s random split" % name)
    ax.set_xticks(x, C.VALVES); ax.set_ylabel("test AUC (mean of seeds)"); ax.legend(fontsize=8)
    _save(fig, "fig_leakage.png")


def fig_frames(frame_store, scores, q):
    v = C.VALVES[0]
    fs = frame_store.get(v)
    if fs is None:
        return
    r1 = scores[(scores.run == "R1") & (scores.method == "IDNN-R") & (scores.valve == v) & (scores.partition == "test") & (scores.seed == C.SEEDS[0])]
    files = list(fs["files"])
    fault = r1[r1.label == 1].sort_values("score").iloc[len(r1[r1.label == 1]) // 2].file      # typical fault
    fa = r1[r1.label == 0].sort_values("score").iloc[-1].file                                    # worst false alarm
    fig, ax = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
    for a, f, title in ((ax[0], fault, "typical fault clip"), (ax[1], fa, "highest-scoring normal clip (false alarm)")):
        e = fs["e_std"][files.index(f)]
        a.plot(e, lw=0.8)
        K = max(1, int(np.ceil(q * len(e))))
        a.axhline(e.mean(), color="C1", ls="--", lw=1, label="mean = %.2f" % e.mean())
        a.axhline(np.sort(e)[-K:].mean(), color="C3", ls="-", lw=1, label="top-q mean = %.2f" % np.sort(e)[-K:].mean())
        a.set_title("%s: %s" % (title, f), fontsize=9); a.set_ylabel("e_t"); a.legend(fontsize=8)
    ax[1].set_xlabel("frame")
    _save(fig, "fig_frame_scores.png")


def write_tables(tables):
    TABS().mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(TABS() / (name + ".csv"), index=False)


def summary(obj):
    save_json(obj, C.RESULTS / "summary.json")
