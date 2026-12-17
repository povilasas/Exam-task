"""Tuning (R0) and final runs R1-R5 (report Chapters 6, 8, 9)."""
import json, time

import numpy as np
import pandas as pd

from . import config as C
from .evaluate import frozen, guard_test
from .features import FeatureStore
from .metrics import auc
from .models.image_gmm import ImageGMM, features as img_features
from .scoring import frame_scores, i2_stats, idnn_variants, pool
from .train import Identity, Scaler, residuals, train
from .utils import log, save_json


# ---------------------------------------------------------------- data access
def load(split, valve, kind="ch1", with_test=False):
    fs = FeatureStore(valve, kind)
    s = split[split.valve == valve]
    d = {"fs": fs}
    tr = s[(s.partition == "train") & (s.label == 0)]
    va = s[s.partition == "val"]
    d["train_files"] = list(tr.file)
    d["val"] = va.reset_index(drop=True)
    d["Xtr"] = fs.get(d["train_files"])
    d["Xva"] = fs.get(list(va.file))
    if with_test:
        te = guard_test(s).reset_index(drop=True)
        d["test"] = te
        d["Xte"] = fs.get(list(te.file))
    return d


def val_auc(scores, val_df):
    y = val_df.label.values
    return auc(scores[y == 1], scores[y == 0])


def _rows(run, method, valve, seed, split_seed, df, scores, partition):
    return [{"run": run, "method": method, "valve": valve, "seed": seed, "split_seed": split_seed,
             "partition": partition, "file": f, "label": int(l), "block": b, "score": float(s)}
            for f, l, b, s in zip(df.file, df.label, df.block, scores)]


def ae_scores(model, X):
    return pool(frame_scores(residuals(model, X)), 1.0)


# ---------------------------------------------------------------- tuning
def sample_configs(space, cycle_key, n, seed):
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    cycle = space[cycle_key]
    i = 0
    while len(out) < n and i < 10000:
        cfg = {k: v[rng.integers(len(v))] for k, v in space.items()}
        cfg[cycle_key] = cycle[len(out) % len(cycle)]
        key = json.dumps(cfg, sort_keys=True, default=float)
        i += 1
        if key in seen:
            continue
        seen.add(key)
        out.append({k: (float(v) if isinstance(v, float) else int(v)) for k, v in cfg.items()})
    return out


def tune(split, train_log):
    part_path = C.RESULTS / "tuning_partial.csv"
    done = pd.read_csv(part_path).to_dict("records") if part_path.exists() else []
    rows = []
    best = {}
    for method, space, ck in (("S-A", C.AE_SPACE, "frames"), ("S-B", C.IDNN_SPACE, "context")):
        cfgs = sample_configs(space, ck, C.N_TUNE, C.SAMPLER_SEED)
        for t, cfg in enumerate(cfgs):
            prev = [r for r in done if r["method"] == method and r["trial"] == t and r["config"] == json.dumps(cfg)]
            if prev:
                rows.append(prev[0]); log("tune %s trial %d: already done (%.4f)" % (method, t, prev[0]["mean_val_auc"]))
                continue
            log("tune %s trial %d/%d: %s" % (method, t, len(cfgs) - 1, json.dumps(cfg)))
            c0 = time.process_time()
            res = {"method": method, "trial": t, "config": json.dumps(cfg)}
            try:
                for v in C.VALVES:
                    d = load(split, v)
                    sc = Scaler(d["Xtr"])
                    m = train(method, cfg, sc(d["Xtr"]), sc(d["Xva"][d["val"].label.values == 0]), C.TUNE_SEED,
                              log_rows=train_log, tag={"stage": "tune", "method": method, "trial": t, "valve": v})
                    s = ae_scores(m, sc(d["Xva"]))
                    res["auc_" + v] = val_auc(s, d["val"])
                res["mean_val_auc"] = float(np.mean([res["auc_" + v] for v in C.VALVES]))
                res["status"] = "ok"
            except Exception as e:  # recorded as an unsuccessful trial
                res["status"] = "failed: %s" % e
                res["mean_val_auc"] = np.nan
            res["cpu_s"] = round(time.process_time() - c0, 1)
            rows.append(res)
            pd.DataFrame(rows).to_csv(part_path, index=False)
            log("tune %s trial %d: %s %.4f" % (method, t, res["status"], res["mean_val_auc"]))
        ok = [r for r in rows if r["method"] == method and r["status"] == "ok"]
        best[method] = json.loads(max(ok, key=lambda r: r["mean_val_auc"])["config"])
    # q for IDNN-R and S-B+I1 on the selected S-B network
    qrows = []
    for v in C.VALVES:
        d = load(split, v)
        sc = Scaler(d["Xtr"])
        yv = d["val"].label.values
        m = train("S-B", best["S-B"], sc(d["Xtr"]), sc(d["Xva"][yv == 0]), C.TUNE_SEED)
        r = residuals(m, sc(d["Xva"]))
        mu, sg = i2_stats(r[yv == 0])
        for q in C.Q_GRID:
            for i2 in (False, True):
                e = frame_scores(r, mu, sg) if i2 else frame_scores(r)
                qrows.append({"valve": v, "q": q, "I2": i2, "val_auc": val_auc(pool(e, q), d["val"])})
    qdf = pd.DataFrame(qrows)
    qmean = qdf[qdf.I2].groupby("q").val_auc.mean()
    best["q"] = float(qmean.idxmax())
    # image method
    grows = []
    feats = image_features(split, with_test=False)
    for pca in C.GMM_SPACE["pca"]:
        for k in C.GMM_SPACE["components"]:
            for cov in C.GMM_SPACE["covariance"]:
                res = {"method": "S-C", "trial": len(grows), "config": json.dumps({"pca": pca, "components": k, "covariance": cov})}
                c0 = time.process_time()
                try:
                    for v in C.VALVES:
                        f = feats[v]
                        g = ImageGMM(pca, k, cov, C.TUNE_SEED).fit(f["train"])
                        res["auc_" + v] = val_auc(g.score(f["val"]), f["val_df"])
                    res["mean_val_auc"] = float(np.mean([res["auc_" + v] for v in C.VALVES]))
                    res["status"] = "ok"
                except Exception as e:
                    res["status"] = "failed: %s" % e
                    res["mean_val_auc"] = np.nan
                res["cpu_s"] = round(time.process_time() - c0, 1)
                grows.append(res)
                log("tune S-C %s: %s %.4f" % (res["config"], res["status"], res["mean_val_auc"]))
    rows += grows
    ok = [r for r in grows if r["status"] == "ok"]
    best["S-C"] = json.loads(max(ok, key=lambda r: r["mean_val_auc"])["config"])
    pd.DataFrame(rows).to_csv(C.RESULTS / "tuning_record.csv", index=False)
    qdf.to_csv(C.RESULTS / "tuning_q.csv", index=False)
    return best


def image_features(split, with_test):
    """ResNet34 patch features; min-max scaling from training normals of the valve."""
    out = {}
    for v in C.VALVES:
        d = load(split, v, with_test=with_test)
        lo, hi = float(d["Xtr"].min()), float(d["Xtr"].max())
        cache = C.CACHE_DIR / ("%s_img_seed0.npz" % v)
        files_all = list(d["train_files"]) + list(d["val"].file) + (list(d["test"].file) if with_test else [])
        have = {}
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            have = dict(zip(z["files"], z["F"]))
        need = [f for f in files_all if f not in have]
        if need:
            F = img_features(d["fs"].get(need), lo, hi)
            have.update(dict(zip(need, F)))
            np.savez(cache, files=np.array(list(have.keys()), dtype=object), F=np.stack(list(have.values())))
        get = lambda files: np.stack([have[f] for f in files])
        out[v] = {"train": get(d["train_files"]), "val": get(list(d["val"].file)), "val_df": d["val"]}
        if with_test:
            out[v]["test"] = get(list(d["test"].file)); out[v]["test_df"] = d["test"]
    return out


# ---------------------------------------------------------------- final runs
def run_main(split, train_log, frame_store):
    """R1: all methods, split seed 0, seeds 0-4."""
    best = frozen()["settings"]
    rows = []
    feats = image_features(split, with_test=True)
    for v in C.VALVES:
        d = load(split, v, with_test=True)
        sc = Scaler(d["Xtr"])
        yv = d["val"].label.values
        Xtr, Xvn, Xva, Xte = sc(d["Xtr"]), sc(d["Xva"][yv == 0]), sc(d["Xva"]), sc(d["Xte"])
        lev_v, lev_t = d["fs"].get_level(list(d["val"].file)), d["fs"].get_level(list(d["test"].file))
        for seed in C.SEEDS:
            rows += _rows("R1", "S0", v, seed, 0, d["val"], lev_v, "val")
            rows += _rows("R1", "S0", v, seed, 0, d["test"], lev_t, "test")
            m = train("S-A", best["S-A"], Xtr, Xvn, seed, log_rows=train_log,
                      tag={"stage": "R1", "method": "S-A", "valve": v, "seed": seed})
            rows += _rows("R1", "S-A", v, seed, 0, d["val"], ae_scores(m, Xva), "val")
            rows += _rows("R1", "S-A", v, seed, 0, d["test"], ae_scores(m, Xte), "test")
            m = train("S-B", best["S-B"], Xtr, Xvn, seed, log_rows=train_log,
                      tag={"stage": "R1", "method": "S-B", "valve": v, "seed": seed})
            rv, rt = residuals(m, Xva), residuals(m, Xte)
            mu, sg = i2_stats(rv[yv == 0])
            for part, r, df in (("val", rv, d["val"]), ("test", rt, d["test"])):
                for name, s in idnn_variants(r, mu, sg, best["q"]).items():
                    rows += _rows("R1", name, v, seed, 0, df, s, part)
            if seed == C.SEEDS[0]:
                frame_store[v] = {"files": np.array(d["test"].file), "e_std": frame_scores(rt, mu, sg),
                                  "e_plain": frame_scores(rt)}
            g = ImageGMM(best["S-C"]["pca"], best["S-C"]["components"], best["S-C"]["covariance"], seed).fit(feats[v]["train"])
            rows += _rows("R1", "S-C", v, seed, 0, d["val"], g.score(feats[v]["val"]), "val")
            rows += _rows("R1", "S-C", v, seed, 0, d["test"], g.score(feats[v]["test"]), "test")
            log("R1 %s seed %d done" % (v, seed))
    return rows


def run_idnn(run, split, split_seed, kind="ch1", names=("S-B", "IDNN-R"), rename=None, train_log=None):
    """R2 (other block splits), R3 (random split), R4 (8-microphone mean features)."""
    best = frozen()["settings"]
    rows = []
    for v in C.VALVES:
        d = load(split, v, kind=kind, with_test=True)
        sc = Scaler(d["Xtr"])
        yv = d["val"].label.values
        for seed in C.SEEDS:
            m = train("S-B", best["S-B"], sc(d["Xtr"]), sc(d["Xva"][yv == 0]), seed, log_rows=train_log,
                      tag={"stage": run, "method": "S-B", "valve": v, "seed": seed})
            rv, rt = residuals(m, sc(d["Xva"])), residuals(m, sc(d["Xte"]))
            mu, sg = i2_stats(rv[yv == 0])
            for part, r, df in (("val", rv, d["val"]), ("test", rt, d["test"])):
                sc_all = idnn_variants(r, mu, sg, best["q"])
                for name in names:
                    rows += _rows(run, (rename or {}).get(name, name), v, seed, split_seed, df, sc_all[name], part)
        log("%s %s done" % (run, v))
    return rows


def run_official(inv, train_log):
    """R5 / V8: S-A with the official baseline protocol [3] (first sorted normals as test, no scaling, 50 epochs)."""
    frozen()
    cfg = {"frames": 5, "hidden": 64, "bottleneck": 8, "lr": 1e-3, "batch": C.OFFICIAL_BATCH}
    rows = []
    for v in C.VALVES:
        fs = FeatureStore(v)
        nm = inv[(inv.valve == v) & (inv.label == 0) & inv.ok].sort_values("number")
        ab = inv[(inv.valve == v) & (inv.label == 1) & inv.ok].sort_values("number")
        test_n = nm.iloc[:len(ab)]
        train_n = nm.iloc[len(ab):]
        test = pd.concat([test_n, ab])
        test = test.assign(block=test.file)
        Xtr, Xte = fs.get(list(train_n.file)), fs.get(list(test.file))
        for seed in C.SEEDS:
            m = train("S-A", cfg, Identity()(Xtr), None, seed, max_epochs=C.OFFICIAL_EPOCHS, early_stop=False)
            rows += _rows("R5", "S-A official", v, seed, -1, test, ae_scores(m, Identity()(Xte)), "test")
        log("R5 %s done" % v)
    return rows
