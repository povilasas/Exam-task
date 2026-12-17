"""One command for the whole study:  python run_all.py
Smoke test on small synthetic data:   python run_all.py --smoke
Each stage writes its outputs to results/ and is skipped when they already exist (delete a file to redo it)."""
import argparse, json, re, subprocess, sys, zipfile

import numpy as np
import pandas as pd

from src import config as C


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="run on synthetic data with tiny settings")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for training the small networks (default 4)")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, args.threads))
    if args.smoke:
        C.apply_smoke()
        C.DATA_DIR, C.CACHE_DIR, C.RESULTS = C.ROOT / "smoke_data", C.ROOT / "smoke_cache", C.ROOT / "smoke_results"
        if not (C.DATA_DIR / C.ARCHIVE).exists():
            from tools.make_synthetic_data import make
            make(C.DATA_DIR / C.ARCHIVE)
    C.RESULTS.mkdir(parents=True, exist_ok=True)

    from src.utils import log, save_json, load_json, Timer, set_seed
    from src.data.download import download
    from src.data.inventory import build_inventory, read_wav_bytes
    from src.data.split import block_split, random_split, fingerprint, check_split
    from src.features import build_cache, logmel
    from src import audit, experiment, stats, report
    from src.evaluate import freeze, frozen, guard_test, TestSetLocked, FROZEN, TEST_LOG
    from src.train import Scaler, train, residuals
    from src.scoring import frame_scores, pool, i2_stats
    from src.metrics import auc, share_rising

    R = C.RESULTS
    checks_path = R / "checks.json"
    checks = load_json(checks_path) if checks_path.exists() else {}

    def check(key, passed, detail):
        checks[key] = {"pass": bool(passed), "detail": detail}
        save_json(checks, checks_path)
        log("check %s: %s (%s)" % (key, "PASS" if passed else "FAIL", detail))

    log("=== run_all start (smoke=%s) ===" % C.SMOKE)
    with Timer("download"):
        archive = download(skip_verify=C.SMOKE)
    with Timer("inventory"):
        inv = build_inventory(archive)
    man = load_json(R / "MANIFEST.json")
    v4 = all((man["counts"][v]["normal"], man["counts"][v]["abnormal"]) == tuple(C.PUBLISHED_COUNTS[v]) for v in C.VALVES)
    check("V4", v4, "found %s; published %s" % (man["counts"], C.PUBLISHED_COUNTS))
    with Timer("features"):
        build_cache(archive, inv, with_mean8=True)

    # ---- splits
    splits = {}
    for ss in C.SPLIT_SEEDS:
        p = R / ("split_seed%d.csv" % ss)
        if not p.exists():
            block_split(inv, ss).to_csv(p, index=False)
        splits[ss] = pd.read_csv(p)
    p = R / "split_random.csv"
    if not p.exists():
        random_split(inv, 0, splits[0]).to_csv(p, index=False)
    split_rand = pd.read_csv(p)
    fps = {("seed%d" % k): fingerprint(s) for k, s in splits.items()}
    fps["random"] = fingerprint(split_rand)
    save_json(fps, R / "split_fingerprints.json")
    v1v2 = [check_split(s) for s in splits.values()]
    check("V1", all(a for a, _ in v1v2) and check_split(split_rand)[0], "no file in two partitions, all splits")
    check("V2", all(b for _, b in v1v2), "first clip dropped exactly at every partition boundary, block splits")
    sizes = splits[0][splits[0].partition != "dropped"].groupby(["valve", "label", "partition"]).size().unstack(fill_value=0)
    sizes.to_csv(R / "split_sizes.csv")
    dropped = splits[0][splits[0].partition == "dropped"].groupby("valve").size()
    dropped.to_csv(R / "split_dropped.csv")

    # ---- V3 before freezing
    if not FROZEN().exists():
        try:
            guard_test(splits[0]); check("V3", False, "test rows returned before freezing")
        except TestSetLocked:
            check("V3", True, "loader refused to return test rows before frozen.json existed")

    # ---- audit
    if not (R / "audit.json").exists():
        with Timer("audit"):
            audit.run(archive, inv, splits[0])
    aud = load_json(R / "audit.json")

    # ---- tuning and freeze
    if not FROZEN().exists():
        tl = []
        with Timer("tuning"):
            best = experiment.tune(splits[0], tl)
        pd.DataFrame(tl).to_csv(R / "train_log_tuning.csv", index=False)
        settings = dict(best)
        settings.update({"seeds": C.SEEDS, "split_seeds": C.SPLIT_SEEDS, "split_fingerprints": fps,
                         "max_epochs": C.MAX_EPOCHS, "patience": C.PATIENCE, "thresh_q": C.THRESH_Q,
                         "I3_kept": aud["A2"]["I3_kept"], "image_weights": C.IMAGE_WEIGHTS, "smoke": C.SMOKE})
        freeze(settings)
    fz = frozen()
    best = fz["settings"]
    log("frozen settings: %s" % json.dumps({k: best[k] for k in ("S-A", "S-B", "q", "S-C")}))

    # ---- final runs
    def run_stage(name, fn):
        p = R / ("scores_%s.csv" % name)
        if p.exists():
            return pd.read_csv(p)
        tl = []
        with Timer(name):
            rows = fn(tl)
        df = pd.DataFrame(rows); df.to_csv(p, index=False)
        if tl:
            pd.DataFrame(tl).to_csv(R / ("train_log_%s.csv" % name), index=False)
        return df

    frame_store = {}
    fpath = R / "frame_scores_R1.npz"
    s1 = run_stage("R1", lambda tl: experiment.run_main(splits[0], tl, frame_store))
    if frame_store:
        np.savez(fpath, **{"%s__%s" % (v, k): a for v, d in frame_store.items() for k, a in d.items()})
    z = np.load(fpath, allow_pickle=True)
    frame_store = {v: {k: z["%s__%s" % (v, k)] for k in ("files", "e_std", "e_plain")} for v in C.VALVES}
    parts = [s1]
    parts.append(run_stage("R2", lambda tl: sum((experiment.run_idnn("R2", splits[ss], ss, train_log=tl) for ss in C.SPLIT_SEEDS[1:]), [])))
    parts.append(run_stage("R3", lambda tl: experiment.run_idnn("R3", split_rand, 0, train_log=tl)))
    if best["I3_kept"]:
        parts.append(run_stage("R4", lambda tl: experiment.run_idnn("R4", splits[0], 0, kind="mean8", names=("IDNN-R",),
                                                                     rename={"IDNN-R": "IDNN-R+I3"}, train_log=tl)))
    parts.append(run_stage("R5", lambda tl: experiment.run_official(inv, tl)))
    scores = pd.concat(parts, ignore_index=True)

    # ---- checks that need trained models or scores
    ps = stats.per_seed(scores)
    r5 = ps[ps.run == "R5"].groupby("valve").auc.mean()
    v8 = float(r5.mean())
    check("V8", abs(v8 - C.PUBLISHED_AUC_S_A) <= C.V8_TOL, "official-protocol S-A valve mean %.3f vs published %.2f +/- %.2f; per valve %s"
          % (v8, C.PUBLISHED_AUC_S_A, C.V8_TOL, {k: round(x, 3) for k, x in r5.items()}))
    rng = np.random.default_rng(0)
    va = scores[(scores.run == "R1") & (scores.method == "IDNN-R") & (scores.partition == "val") & (scores.seed == C.SEEDS[0])]
    perm = []
    for v, g in va.groupby("valve"):
        y, s = g.label.values, g.score.values
        perm += [auc(s[yp == 1], s[yp == 0]) for yp in (rng.permutation(y) for _ in range(100))]
    check("V5", abs(np.mean(perm) - 0.5) <= 0.03, "mean AUC with shuffled validation labels %.3f" % np.mean(perm))
    if "V6" not in checks or "V12" not in checks:
        v = C.VALVES[0]
        d = experiment.load(splits[0], v)
        sc = Scaler(d["Xtr"]); yv = d["val"].label.values
        m1 = train("S-B", best["S-B"], sc(d["Xtr"]), sc(d["Xva"][yv == 0]), C.SEEDS[0])
        m2 = train("S-B", best["S-B"], sc(d["Xtr"]), sc(d["Xva"][yv == 0]), C.SEEDS[0])
        r1v, r2v = residuals(m1, sc(d["Xva"])), residuals(m2, sc(d["Xva"]))
        check("V12", np.array_equal(r1v, r2v), "two trainings of S-B with seed %d on %s give identical residuals" % (C.SEEDS[0], v))
        mu, sg = i2_stats(r1v[yv == 0])
        before = pool(frame_scores(r1v[yv == 0], mu, sg), best["q"])
        files = list(d["val"].file[yv == 0])
        rngc = np.random.default_rng(1)
        Xc = []
        with zipfile.ZipFile(archive) as zf:
            members = inv.set_index("file").member
            for f in files:
                x = read_wav_bytes(zf.read(members[f]))[:, 0].copy()
                rms = np.sqrt(np.mean(x ** 2))
                L = int(0.02 * C.SR)
                for pos in rngc.integers(C.SR, C.N_SAMPLES - C.SR, size=3):
                    x[pos:pos + L] += 5 * rms * rngc.standard_normal(L) * np.exp(-np.arange(L) / (L / 4))
                Xc.append(logmel(x))
        after = pool(frame_scores(residuals(m1, sc(np.stack(Xc))), mu, sg), best["q"])
        R6 = share_rising(before, after)
        check("V6", R6 > 95, "IDNN-R score rose for %.1f %% of %d validation normals with 3 synthetic 20-ms clicks (%s)" % (R6, len(files), v))
    tr = load_json(TEST_LOG()) if TEST_LOG().exists() else {}
    has_commit = bool(re.fullmatch(r"[0-9a-f]{40}", fz["commit"]))
    v13 = bool(tr) and fz["time"] < tr["first_test_read"] and has_commit
    check("V13", v13, "frozen %s, commit %s; first test read %s" % (fz["time"], fz["commit"], tr.get("first_test_read")))

    # ---- unit tests (V3, V7, V9, V10, V11, V12, V14 on synthetic data)
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "tests"], cwd=C.ROOT, capture_output=True, text=True)
    (R / "pytest.txt").write_text(out.stdout + out.stderr, encoding="utf8")
    for vid in ("V3", "V7", "V9", "V10", "V11", "V12", "V14"):
        names = re.findall(r"(PASSED|FAILED|ERROR) tests/\S+::test_%s\w*" % vid.lower(), out.stdout)
        if names:
            check(vid + "_pytest", all(n == "PASSED" for n in names), "%d pytest case(s): %s" % (len(names), ", ".join(names)))

    # ---- statistics, tables and figures
    with Timer("statistics"):
        methods = ["S0", "S-A", "S-B", "S-B+I1", "S-B+I2", "IDNN-R"] + (["IDNN-R+I3"] if best["I3_kept"] else []) + ["S-C"]
        ps_r1 = ps.copy()
        r4 = ps[ps.run == "R4"].assign(run="R1")
        ps_tab = pd.concat([ps[ps.run != "R4"], r4])
        t_auc = stats.table_metric(ps_tab, "R1", methods, "auc")
        t_pauc = stats.table_metric(ps_tab, "R1", methods, "pauc")
        hyp = stats.hypotheses(scores, ps, best["I3_kept"])
        op = stats.operating_point(ps, ["S-A", "S-B", "IDNN-R", "S-C"])
        hm = stats.hanley(ps, methods)
        fails = stats.failure_cases(ps)
        leak = {m: stats.unpaired_bootstrap(scores, m, "R1", m, "R3") for m in ("S-B", "IDNN-R")}
        err = stats.error_analysis(scores, splits[0], frame_store, [m for m in methods if m not in ("IDNN-R+I3",)])
        split_tab = sizes.reset_index()
        report.write_tables({"table_8_1_auc": t_auc, "table_8_2_pauc": t_pauc, "table_8_4_operating_point": op,
                             "hanley_mcneil": hm, "failure_cases": fails, "error_analysis": err,
                             "per_seed_metrics": ps, "split_sizes": split_tab})
        report.fig_auc_per_valve(ps_tab, [m for m in methods])
        report.fig_deltas(hyp)
        report.fig_q(pd.read_csv(R / "tuning_q.csv"))
        tl_r1 = pd.read_csv(R / "train_log_R1.csv") if (R / "train_log_R1.csv").exists() else pd.DataFrame()
        report.fig_training(tl_r1.to_dict("records"))
        report.fig_leakage(leak)
        report.fig_frames(frame_store, scores, best["q"])
        tune_rec = pd.read_csv(R / "tuning_record.csv")
        report.summary({"manifest": man, "frozen": fz, "audit_A2": aud["A2"],
                        "audit_A3_lag1": {v: aud["A3"][v]["cos"][0] for v in C.VALVES},
                        "audit_A3_lag20": {v: aud["A3"][v]["cos"][min(19, len(aud["A3"][v]["cos"]) - 1)] for v in C.VALVES},
                        "audit_A3_random": {v: aud["A3"][v]["random"] for v in C.VALVES},
                        "audit_A4": {v: aud["A4"][v]["auc_S0_nontest"] for v in C.VALVES},
                        "table_8_1_auc": t_auc.to_dict("records"), "table_8_2_pauc": t_pauc.to_dict("records"),
                        "hypotheses": hyp, "operating_point": op.to_dict("records"), "leakage": leak,
                        "failure_cases": fails.to_dict("records"),
                        "error_types": err.groupby(["valve", "type"])[["loudness_driven", "localised", "near_training_block",
                                                                       "undetectable_by_all", "other"]].sum().reset_index().to_dict("records"),
                        "tuning": {"n_trials": int(len(tune_rec)), "n_failed": int((tune_rec.status != "ok").sum()),
                                   "best": {k: best[k] for k in ("S-A", "S-B", "q", "S-C")}},
                        "split_sizes": split_tab.to_dict("records"), "dropped_gap_clips": dropped.to_dict(),
                        "timing": load_json(R / "timing.json"), "checks": checks})
    log("=== run_all finished; results in %s ===" % R)
    log("H1 %s, H2 %s, H3 %s, success %s" % (hyp["H1"]["supported"], hyp["H2"]["supported"], hyp["H3"]["supported"], hyp["success"]))


if __name__ == "__main__":
    main()
