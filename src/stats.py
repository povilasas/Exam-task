"""Statistics of report Chapters 8-10: metrics per seed, block bootstrap, hypothesis decisions, error analysis."""
import numpy as np
import pandas as pd

from . import config as C
from .metrics import (auc, pauc, threshold, rates, ppv, false_alarms_per_day, hanley_mcneil_se,
                      mean_sd, spearman)

METRICS = {"auc": auc, "pauc": pauc}


def per_seed(scores):
    """One row per run/method/valve/seed: test AUC, pAUC, TPR and FPR at the validation threshold."""
    out = []
    for (run, m, v, s, ss), g in scores.groupby(["run", "method", "valve", "seed", "split_seed"]):
        te, va = g[g.partition == "test"], g[g.partition == "val"]
        a, n = te.score[te.label == 1].values, te.score[te.label == 0].values
        row = {"run": run, "method": m, "valve": v, "seed": s, "split_seed": ss,
               "auc": auc(a, n), "pauc": pauc(a, n), "n_anom": len(a), "n_norm": len(n)}
        if len(va):
            tau = threshold(va.score[va.label == 0].values, C.THRESH_Q)
            row["tpr"], row["fpr"] = rates(a, n, tau)
        out.append(row)
    return pd.DataFrame(out)


def table_metric(ps, run, methods, metric):
    rows = []
    for m in methods:
        g = ps[(ps.run == run) & (ps.method == m)]
        if g.empty:
            continue
        row = {"method": m}
        for v in C.VALVES:
            mu, sd = mean_sd(g[g.valve == v][metric])
            row[v] = "%.3f ± %.3f" % (mu, sd)
        per_seed_mean = g.groupby("seed")[metric].mean()
        mu, sd = mean_sd(per_seed_mean)
        row["Mean"] = "%.3f ± %.3f" % (mu, sd)
        row["mean_value"] = mu
        rows.append(row)
    return pd.DataFrame(rows)


def _arrays(scores, method, valve, run=None):
    g = scores[(scores.method == method) & (scores.valve == valve) & (scores.partition == "test")]
    if run:
        g = g[g.run == run]
    piv = g.pivot_table(index="file", columns="seed", values="score").sort_index()
    meta = g.drop_duplicates("file").set_index("file").loc[piv.index]
    return piv.values.T, meta.label.values, meta.block.values   # (seeds, clips)


def _metric_matrix(S, y, idx, metric):
    f = METRICS[metric]
    yy = y[idx]
    return np.mean([f(s[idx][yy == 1], s[idx][yy == 0]) for s in S])


def paired_bootstrap(scores, A, B, metric="auc", runA=None, runB=None, B_boot=None, seed=None):
    """D-2: mean over valves of seed-mean metric(A) - metric(B); test blocks resampled within valve and class."""
    rng = np.random.default_rng(C.BOOT_SEED if seed is None else seed)
    B_boot = B_boot or C.B_BOOT
    data = {}
    for v in C.VALVES:
        SA, y, blocks = _arrays(scores, A, v, runA)
        SB, yb, _ = _arrays(scores, B, v, runB)
        assert np.array_equal(y, yb)
        groups = {lab: [np.where((blocks == b) & (y == lab))[0] for b in np.unique(blocks[y == lab])] for lab in (0, 1)}
        data[v] = (SA, SB, y, groups)
    per_valve = {v: _metric_matrix(d[0], d[2], np.arange(len(d[2])), metric) - _metric_matrix(d[1], d[2], np.arange(len(d[2])), metric)
                 for v, d in data.items()}
    point = float(np.mean(list(per_valve.values())))
    boots = []
    for _ in range(B_boot):
        deltas = []
        for v, (SA, SB, y, groups) in data.items():
            idx = np.concatenate([np.concatenate([groups[lab][k] for k in rng.integers(len(groups[lab]), size=len(groups[lab]))])
                                  for lab in (0, 1)])
            deltas.append(_metric_matrix(SA, y, idx, metric) - _metric_matrix(SB, y, idx, metric))
        boots.append(np.mean(deltas))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"estimate": point, "ci_low": float(lo), "ci_high": float(hi), "per_valve": per_valve, "boot_sd": float(np.std(boots))}


def unpaired_bootstrap(scores, method_block, run_block, method_rand, run_rand):
    """Difference random split - block split for the leakage test (independent resamples)."""
    rng = np.random.default_rng(C.BOOT_SEED + 1)
    def prep(method, run):
        out = {}
        for v in C.VALVES:
            S, y, blocks = _arrays(scores, method, v, run)
            out[v] = (S, y, {lab: [np.where((blocks == b) & (y == lab))[0] for b in np.unique(blocks[y == lab])] for lab in (0, 1)})
        return out
    Pb, Pr = prep(method_block, run_block), prep(method_rand, run_rand)
    def stat(P, resample):
        vals = []
        for v, (S, y, groups) in P.items():
            if resample:
                idx = np.concatenate([np.concatenate([groups[lab][k] for k in rng.integers(len(groups[lab]), size=len(groups[lab]))]) for lab in (0, 1)])
            else:
                idx = np.arange(len(y))
            vals.append(_metric_matrix(S, y, idx, "auc"))
        return np.mean(vals), vals
    pb, vb = stat(Pb, False); pr, vr = stat(Pr, False)
    boots = [stat(Pr, True)[0] - stat(Pb, True)[0] for _ in range(C.B_BOOT)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"block": pb, "random": pr, "estimate": pr - pb, "ci_low": float(lo), "ci_high": float(hi),
            "block_per_valve": dict(zip(C.VALVES, vb)), "random_per_valve": dict(zip(C.VALVES, vr))}


def hypotheses(scores, ps, has_i3):
    res = {}
    r1 = scores[scores.run == "R1"]
    res["H1"] = paired_bootstrap(r1, "IDNN-R", "S-B", "auc")
    res["H1"]["supported"] = bool(res["H1"]["estimate"] >= 0.03 and res["H1"]["ci_low"] > 0)
    res["H1_splits"] = {}
    for ss in C.SPLIT_SEEDS[1:]:
        r2 = scores[(scores.run == "R2") & (scores.split_seed == ss)]
        if not r2.empty:
            h = paired_bootstrap(r2, "IDNN-R", "S-B", "auc")
            h["supported"] = bool(h["estimate"] >= 0.03 and h["ci_low"] > 0)
            res["H1_splits"][int(ss)] = h
    res["H2"] = paired_bootstrap(r1, "IDNN-R", "S-B", "pauc")
    res["H2"]["supported"] = bool(res["H2"]["estimate"] >= 0.03 and res["H2"]["ci_low"] > 0)
    g = ps[ps.run == "R1"]
    sm = g.groupby(["method", "valve"]).auc.mean()
    diffs = {v: float(sm["IDNN-R", v] - sm["S-B", v]) for v in C.VALVES}
    res["H3"] = {"per_valve": diffs, "min": min(diffs.values()), "supported": bool(min(diffs.values()) >= -0.01)}
    res["ablation_I1"] = paired_bootstrap(r1, "S-B+I1", "S-B", "auc")
    res["ablation_I2"] = paired_bootstrap(r1, "S-B+I2", "S-B", "auc")
    if has_i3:
        both = scores[scores.run.isin(["R1", "R4"])]
        res["H4_I3"] = paired_bootstrap(both, "IDNN-R+I3", "IDNN-R", "auc", runA="R4", runB="R1")
    base = [float(sm["S-B", v]) for v in C.VALVES]
    gain = [diffs[v] for v in C.VALVES]
    res["H4_rank"] = {"rho": spearman(base, gain), "S-B_auc": dict(zip(C.VALVES, base)), "gain": diffs}
    res["success"] = bool(res["H1"]["supported"] and res["H3"]["supported"])
    return res


def operating_point(ps, methods):
    rows = []
    g = ps[(ps.run == "R1") & ps.method.isin(methods)]
    for m in methods:
        h = g[g.method == m]
        tpr, fpr = h.tpr.mean(), h.fpr.mean()
        row = {"method": m, "TPR": tpr, "FPR": fpr}
        for pi in C.PI_D:
            row["PPV_%g" % pi] = ppv(tpr, fpr, pi)
            row["FA_day_%g" % pi] = false_alarms_per_day(fpr, pi, C.CLIPS_PER_DAY)
        row["valves_FPR_gt_0.10"] = int((h.groupby("valve").fpr.mean() > 0.10).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def hanley(ps, methods):
    rows = []
    g = ps[ps.run == "R1"]
    for m in methods:
        for v in C.VALVES:
            h = g[(g.method == m) & (g.valve == v)]
            if h.empty:
                continue
            A = h.auc.mean()
            rows.append({"method": m, "valve": v, "auc": A, "se": hanley_mcneil_se(A, int(h.n_anom.iloc[0]), int(h.n_norm.iloc[0]))})
    return pd.DataFrame(rows)


def failure_cases(ps):
    g = ps[ps.run == "R1"]
    sm = g.groupby(["method", "valve"]).agg(auc=("auc", "mean"), fpr=("fpr", "mean")).reset_index()
    s0 = sm[sm.method == "S0"].set_index("valve").auc
    sm["below_S0"] = [r.auc < s0[r.valve] for r in sm.itertuples()]
    sm["fpr_gt_0.10"] = sm.fpr > 0.10
    return sm[(sm.method != "S0") & (sm.below_S0 | sm["fpr_gt_0.10"])]


def error_analysis(scores, split, frame_store, methods_all):
    """10 worst false alarms and 10 worst misses of IDNN-R per valve, with flags (report Table 10.1)."""
    r1 = scores[(scores.run == "R1") & (scores.partition == "test")]
    val = scores[(scores.run == "R1") & (scores.partition == "val") & (scores.label == 0)]
    mean = r1.groupby(["method", "valve", "file", "label"]).score.mean().reset_index()
    taus = val.groupby(["method", "valve", "seed"]).score.quantile(C.THRESH_Q).groupby(["method", "valve"]).mean()
    rows = []
    for v in C.VALVES:
        sp = split[split.valve == v].set_index("number")
        train_numbers = set(sp.index[sp.partition == "train"])
        idr = mean[(mean.method == "IDNN-R") & (mean.valve == v)]
        s0 = mean[(mean.method == "S0") & (mean.valve == v)].set_index("file").score
        fsx = frame_store.get(v)
        for kind, sel in (("false alarm", idr[idr.label == 0].nlargest(10, "score")),
                          ("miss", idr[idr.label == 1].nsmallest(10, "score"))):
            pool_lab = 0 if kind == "false alarm" else 1
            s0_pool = s0[idr[idr.label == pool_lab].file]
            for r in sel.itertuples():
                num = int(r.file.split("/")[-1].split(".")[0])
                pct = float((s0_pool < s0[r.file]).mean())
                row = {"valve": v, "type": kind, "file": r.file, "score": r.score, "level_dB": float(s0[r.file]),
                       "S0_percentile": pct}
                if fsx is not None:
                    i = list(fsx["files"]).index(r.file)
                    e = fsx["e_std"][i]
                    row["peak_frame"] = int(np.argmax(e)); row["peak_ratio"] = float(e.max() / e.mean())
                row["loudness_driven"] = pct >= 0.9 if kind == "false alarm" else pct <= 0.1
                row["localised"] = row.get("peak_ratio", 0) >= 3.0
                row["near_training_block"] = kind == "false alarm" and ((num - 1) in train_numbers or (num + 1) in train_numbers or (num - 2) in train_numbers or (num + 2) in train_numbers)
                if kind == "miss":
                    row["undetectable_by_all"] = all(
                        mean[(mean.method == m) & (mean.valve == v) & (mean.file == r.file)].score.iloc[0] <= taus[m, v]
                        for m in methods_all if (m, v) in taus.index)
                else:
                    row["undetectable_by_all"] = False
                row["other"] = not (row["loudness_driven"] or row["localised"] or row["near_training_block"] or row["undetectable_by_all"])
                rows.append(row)
    return pd.DataFrame(rows)
