"""Unit checks of report Table 7.1 that need no real data (V3, V7, V9, V10, V11, V12, V14)."""
import io, math, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from sklearn.metrics import roc_auc_score

from src import config as C
from src import metrics as M
from src.features import logmel, mel_basis, level_db
from src.data.inventory import read_wav_bytes, BadAudio
from src.data.split import block_split, check_split
from src.scoring import pool, frame_scores
from src.train import train, residuals


# ---------------- V7: worked examples of the metric reference
def test_v7_level_and_snr():
    assert level_db([0.1, -0.1, 0.2, -0.2]) == pytest.approx(-16.0206, abs=1e-3)
    assert 10 * math.log10(0.02 / 0.08) == pytest.approx(-6.0206, abs=1e-3)


def test_v7_cosine_ncc_loss():
    assert M.cosine([1, 2, 2], [2, 2, 1]) == pytest.approx(8 / 9, abs=1e-9)
    assert M.peak_ncc([1, 0, -1], [1, 1, -1], max_lag=2) == pytest.approx(2 / math.sqrt(6), abs=1e-9)
    assert M.loss_mse([1, 2, 3], [1.5, 2, 2]) == pytest.approx(0.41667, abs=1e-4)


def test_v7_auc_matches_example_and_sklearn():
    n, a = [0.20, 0.35, 0.50, 0.70], [0.30, 0.60, 0.90]
    assert M.auc(a, n) == pytest.approx(8 / 12, abs=1e-9)
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, n = rng.normal(1, 1, 30).round(1), rng.normal(0, 1, 50).round(1)    # rounding creates ties
        y = np.r_[np.ones(30), np.zeros(50)]
        assert M.auc(a, n) == pytest.approx(roc_auc_score(y, np.r_[a, n]), abs=1e-9)


def test_v7_pauc_own_and_sklearn_differ():
    normals = [0.70, 0.65, 0.55, 0.50, 0.45, 0.40, 0.35, 0.25, 0.20, 0.10]
    anoms = [0.30, 0.60, 0.90]
    assert M.pauc(anoms, normals, 0.1) == pytest.approx(1 / 3, abs=1e-9)
    y = np.r_[np.ones(3), np.zeros(10)]
    mcclish = roc_auc_score(y, np.r_[anoms, normals], max_fpr=0.1)
    assert abs(mcclish - 1 / 3) > 0.1           # AI error 4: sklearn returns the McClish value, not DCASE pAUC


def test_v7_threshold_rates_ppv():
    tpr, fpr = 0.5, 0.05
    assert M.ppv(tpr, fpr, 0.01) == pytest.approx(0.0917, abs=1e-3)
    assert M.false_alarms_per_day(fpr, 0.01) == pytest.approx(427.68, abs=0.01)
    n = np.r_[np.ones(10), np.zeros(190)]; a = np.r_[np.ones(42), np.zeros(42)]
    assert M.rates(a, n, 0.5) == (0.5, 0.05)


def test_v7_seed_stats_and_se():
    m, sd = M.mean_sd([0.71, 0.69, 0.74, 0.70, 0.72])
    assert m == pytest.approx(0.712, abs=1e-9) and sd == pytest.approx(0.0192, abs=1e-4)
    assert M.hanley_mcneil_se(0.70, 84, 198) == pytest.approx(0.036, abs=1e-3)


def test_v7_spearman_and_checks_metrics():
    # rank differences (1, -1, 1, -1) -> rho = 0.6
    assert M.spearman([1, 2, 3, 4], [2, 1, 4, 3]) == pytest.approx(0.6, abs=1e-9)
    assert M.share_rising([1] * 100, [2] * 97 + [0] * 3) == pytest.approx(97.0)
    assert M.relative_loss_reduction(0.80, 0.05) == pytest.approx(93.75)


def test_v7_top_q_pooling_example():
    normal = np.full((1, 10), 2.0)
    fault = np.array([[1] * 8 + [9, 9]], float)
    assert pool(normal, 1.0)[0] == pytest.approx(2.0) and pool(fault, 1.0)[0] == pytest.approx(2.6)
    assert pool(normal, 0.2)[0] == pytest.approx(2.0) and pool(fault, 0.2)[0] == pytest.approx(9.0)


# ---------------- V9: features
def test_v9_frames_and_sine_band():
    t = np.arange(C.N_SAMPLES) / C.SR
    X = logmel(0.1 * np.sin(2 * np.pi * 1000 * t).astype(np.float32))
    assert X.shape == (C.N_FRAMES, C.N_MELS)
    import librosa
    centres = librosa.mel_frequencies(n_mels=C.N_MELS + 2, fmax=C.SR / 2)[1:-1]
    expected = int(np.argmin(abs(centres - 1000)))
    assert abs(int(np.argmax(X.mean(0))) - expected) <= 1


# ---------------- V10: corrupt files raise
def _wav(n=C.N_SAMPLES, ch=C.N_CH, sr=C.SR):
    buf = io.BytesIO(); sf.write(buf, np.zeros((n, ch), np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_v10_corrupt_and_wrong_format_raise():
    good = _wav()
    read_wav_bytes(good)
    with pytest.raises(BadAudio):
        read_wav_bytes(good[: len(good) // 2])       # truncated
    with pytest.raises(BadAudio):
        read_wav_bytes(b"not a wav file")
    with pytest.raises(BadAudio):
        read_wav_bytes(_wav(ch=2))


# ---------------- V11, V12: training
def _toy(seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((8, 40, C.N_MELS)).astype(np.float32)


def test_v11_overfit_tiny_batch():
    X = _toy()
    cfg = {"context": 4, "hidden": 128, "bottleneck": 32, "lr": 3e-3, "batch": 64}
    rows = []
    train("S-B", cfg, X[:1], None, 0, max_epochs=200, early_stop=False, log_rows=rows)
    l0, lN = rows[0]["train_loss"], rows[-1]["train_loss"]
    assert M.relative_loss_reduction(l0, lN) >= 90


def test_v12_same_seed_same_scores():
    X = _toy()
    cfg = {"context": 2, "hidden": 32, "bottleneck": 8, "lr": 1e-3, "batch": 64}
    a = residuals(train("S-B", cfg, X[:6], X[6:], 3, max_epochs=3), X)
    b = residuals(train("S-B", cfg, X[:6], X[6:], 3, max_epochs=3), X)
    assert np.array_equal(a, b)


# ---------------- V3: test set locked before freezing; V1/V2 on a synthetic inventory
def _inventory():
    rows = []
    for v, (nn, na) in C.PUBLISHED_COUNTS.items():
        rows += [{"file": "%s/normal/%08d.wav" % (v, i), "valve": v, "label": 0, "number": i, "ok": True} for i in range(nn)]
        rows += [{"file": "%s/abnormal/%08d.wav" % (v, i), "valve": v, "label": 1, "number": i, "ok": True} for i in range(na)]
    return pd.DataFrame(rows)


def test_v3_test_loader_locked(tmp_path, monkeypatch):
    from src import evaluate
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    split = block_split(_inventory(), 0)
    with pytest.raises(evaluate.TestSetLocked):
        evaluate.guard_test(split)
    evaluate.freeze({"x": 1})
    assert len(evaluate.guard_test(split)) > 0


def test_v1_v2_block_split_properties():
    for seed in (0, 1, 2):
        split = block_split(_inventory(), seed)
        assert check_split(split) == (True, True)
        assert set(split[split.label == 1].partition) == {"val", "test"}


# ---------------- V14: issues raised by the AI assistant, kept as tests
def test_v14_public_ids_only():
    # AI error 1: counts were first reported for 7 model IDs; only 00/02/04/06 are public
    assert C.VALVES == ["id_00", "id_02", "id_04", "id_06"]
    assert sum(n for n, _ in C.PUBLISHED_COUNTS.values()) == 3691
    assert sum(a for _, a in C.PUBLISHED_COUNTS.values()) == 479


def test_v14_test_set_share_of_faults():
    # AI error 8: the guide called the test set "balanced"; with the block split it holds about 30 % faults
    split = block_split(_inventory(), 0)
    te = split[split.partition == "test"]
    assert 0.2 < te.label.mean() < 0.4
