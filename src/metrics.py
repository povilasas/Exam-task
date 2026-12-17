"""Metrics of the metric reference (report Chapter 5). Worked examples are unit tests (V7)."""
import math

import numpy as np
from scipy.stats import rankdata


def auc(scores_anom, scores_norm):
    """C-1: Mann-Whitney AUC, ties count 1/2."""
    a = np.asarray(scores_anom, float); n = np.asarray(scores_norm, float)
    r = rankdata(np.concatenate([a, n]))
    na, nn = len(a), len(n)
    return (r[:na].sum() - na * (na + 1) / 2) / (na * nn)


def pauc(scores_anom, scores_norm, p=0.1):
    """C-2: DCASE pAUC [8]: share of (anomaly, normal) pairs ranked correctly among the floor(p*N_N) highest normals."""
    a = np.asarray(scores_anom, float); n = np.sort(np.asarray(scores_norm, float))[::-1]
    k = int(math.floor(p * len(n)))
    if k < 1:
        return float("nan")
    top = n[:k]
    h = (a[:, None] > top[None, :]).astype(float) + 0.5 * (a[:, None] == top[None, :])
    return h.sum() / (k * len(a))


def threshold(val_normal_scores, q=0.95):
    """C-3: tau = 95th percentile of validation-normal scores."""
    return float(np.quantile(np.asarray(val_normal_scores, float), q))


def rates(scores_anom, scores_norm, tau):
    """C-3: TPR and realised FPR at tau (score > tau raises an alarm)."""
    return float(np.mean(np.asarray(scores_anom) > tau)), float(np.mean(np.asarray(scores_norm) > tau))


def ppv(tpr, fpr, pi):
    """C-4: precision at deployment prevalence pi."""
    den = tpr * pi + fpr * (1 - pi)
    return float(tpr * pi / den) if den > 0 else float("nan")


def false_alarms_per_day(fpr, pi, clips_per_day=8640):
    """C-4."""
    return float(clips_per_day * (1 - pi) * fpr)


def hanley_mcneil_se(A, n_anom, n_norm):
    """D-3."""
    q1 = A / (2 - A); q2 = 2 * A * A / (1 + A)
    var = (A * (1 - A) + (n_anom - 1) * (q1 - A * A) + (n_norm - 1) * (q2 - A * A)) / (n_anom * n_norm)
    return float(math.sqrt(max(var, 0.0)))


def mean_sd(values):
    """D-1: mean and sample SD (R - 1 in the denominator)."""
    v = np.asarray(values, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def spearman(x, y):
    """E-1: Spearman rank correlation (average ranks for ties)."""
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def cosine(u, v):
    """A-2."""
    u = np.asarray(u, float); v = np.asarray(v, float)
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def peak_ncc(x, y, max_lag=160):
    """A-3: max over |k| <= max_lag of sum_n x_n y_{n+k} / (||x|| ||y||)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    from scipy.signal import correlate
    c = correlate(y, x, mode="full", method="fft")
    mid = len(x) - 1
    seg = c[mid - max_lag: mid + max_lag + 1]
    return float(seg.max() / (np.linalg.norm(x) * np.linalg.norm(y)))


def loss_mse(X, Xhat):
    """B-1: mean squared error over vectors and outputs."""
    return float(np.mean((np.asarray(X, float) - np.asarray(Xhat, float)) ** 2))


def share_rising(before, after):
    """F-1: percentage of clips whose score rises."""
    return float(100.0 * np.mean(np.asarray(after) > np.asarray(before)))


def relative_loss_reduction(l0, lN):
    """F-2."""
    return float(100.0 * (l0 - lN) / l0)
