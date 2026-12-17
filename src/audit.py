"""Dataset audits A1-A4 (report Section 3.2)."""
import zipfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .data.inventory import read_wav_bytes
from .features import FeatureStore
from .metrics import auc, cosine, peak_ncc
from .utils import load_json, log, save_json


def a2_microphones(archive, inv, n_clips=20):
    out = {}
    with zipfile.ZipFile(archive) as zf:
        for v in C.VALVES:
            nm = inv[(inv.valve == v) & (inv.label == 0) & inv.ok].sort_values("number")
            pick = nm.iloc[np.linspace(0, len(nm) - 1, min(n_clips, len(nm))).astype(int)]
            vals = []
            for name in pick.member:
                x = read_wav_bytes(zf.read(name))
                vals.append([peak_ncc(x[:, 0], x[:, c]) for c in range(1, C.N_CH)])
            vals = np.array(vals)
            out[v] = {"mean_ncc": float(vals.mean()), "per_channel": vals.mean(0).tolist(), "n_clips": len(pick)}
    out["overall_mean_ncc"] = float(np.mean([out[v]["mean_ncc"] for v in C.VALVES]))
    out["I3_kept"] = out["overall_mean_ncc"] <= 0.99
    return out


def a3_dependence(inv, max_lag=50, n_random=1000):
    out = {}
    rng = np.random.default_rng(0)
    for v in C.VALVES:
        fs = FeatureStore(v)
        nm = inv[(inv.valve == v) & (inv.label == 0) & inv.ok].sort_values("number")
        M = fs.get(list(nm.file)).mean(axis=1)          # clip-mean log-mel, (clips, 64)
        Mc = M - M.mean(0)                              # centred version (deviation from the valve mean)
        res = {"lag": [], "cos": [], "cos_centred": []}
        for lag in range(1, max_lag + 1):
            res["lag"].append(lag)
            res["cos"].append(float(np.mean([cosine(M[i], M[i + lag]) for i in range(len(M) - lag)])))
            res["cos_centred"].append(float(np.mean([cosine(Mc[i], Mc[i + lag]) for i in range(len(M) - lag)])))
        i, j = rng.integers(len(M), size=n_random), rng.integers(len(M), size=n_random)
        keep = i != j
        res["random"] = float(np.mean([cosine(M[a], M[b]) for a, b in zip(i[keep], j[keep])]))
        res["random_centred"] = float(np.mean([cosine(Mc[a], Mc[b]) for a, b in zip(i[keep], j[keep])]))
        out[v] = res
    return out


def a4_loudness(split):
    out = {}
    for v in C.VALVES:
        fs = FeatureStore(v)
        s = split[(split.valve == v) & split.partition.isin(["train", "val"])]
        lev = fs.get_level(list(s.file))
        y = s.label.values
        out[v] = {"auc_S0_nontest": float(auc(lev[y == 1], lev[y == 0])),
                  "L_normal": lev[y == 0].tolist(), "L_abnormal": lev[y == 1].tolist()}
        out[v]["flag"] = out[v]["auc_S0_nontest"] > 0.7
    return out


def run(archive, inv, split):
    man = load_json(C.RESULTS / "MANIFEST.json")
    res = {"A1": {"counts": man["counts"], "n_excluded": man["n_excluded"], "published": C.PUBLISHED_COUNTS}}
    res["A2"] = a2_microphones(archive, inv)
    res["A3"] = a3_dependence(inv)
    res["A4"] = a4_loudness(split)
    save_json(res, C.RESULTS / "audit.json")
    figs = C.RESULTS / "figs"; figs.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for v in C.VALVES:
        r = res["A3"][v]
        l, = ax[0].plot(r["lag"], r["cos"], label=v)
        ax[0].axhline(r["random"], color=l.get_color(), ls=":", lw=1)
        l, = ax[1].plot(r["lag"], r["cos_centred"], label=v)
        ax[1].axhline(r["random_centred"], color=l.get_color(), ls=":", lw=1)
    ax[0].set(xlabel="file-number lag", ylabel="cosine similarity", title="clip-mean log-mel")
    ax[1].set(xlabel="file-number lag", ylabel="cosine similarity", title="centred on the valve mean")
    for a in ax:
        a.axvline(C.BLOCK_NORMAL, color="grey", lw=0.8); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "fig_a3_similarity_lag.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    data, labels = [], []
    for v in C.VALVES:
        data += [res["A4"][v]["L_normal"], res["A4"][v]["L_abnormal"]]
        labels += ["%s\nnormal" % v, "%s\nabnormal" % v]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
    ax.set_ylabel("clip level L, dB")
    fig.tight_layout(); fig.savefig(figs / "fig_a4_loudness.png", dpi=200); plt.close(fig)
    log("audit: mean microphone NCC %.3f; S0 non-test AUC %s" % (
        res["A2"]["overall_mean_ncc"], {v: round(res["A4"][v]["auc_S0_nontest"], 3) for v in C.VALVES}))
    return res
