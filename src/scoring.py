"""Clip scores: mean pooling, I1 top-q pooling (Eq. 4.4) and I2 standardised errors (Eq. 4.3)."""
import math

import numpy as np


def frame_scores(r, mu=None, sigma=None):
    """r: (clips, frames, F) residuals -> e: (clips, frames). mu/sigma: (F,) for I2, else plain squared error."""
    if mu is not None:
        z = (r - mu) / sigma
        return np.mean(z ** 2, axis=-1)
    return np.mean(r ** 2, axis=-1)


def pool(e, q=1.0):
    """Mean of the ceil(q*T) largest frame scores of every clip; q = 1 gives the plain mean."""
    T = e.shape[1]
    K = max(1, math.ceil(q * T))
    if K >= T:
        return e.mean(axis=1)
    part = -np.partition(-e, K - 1, axis=1)[:, :K]
    return part.mean(axis=1)


def i2_stats(r_val_normal):
    """Mean and SD of residuals per band on validation-normal clips."""
    flat = r_val_normal.reshape(-1, r_val_normal.shape[-1])
    return flat.mean(0), flat.std(0) + 1e-8


def idnn_variants(r, mu, sigma, q):
    """Scores of the four IDNN variants from one residual array."""
    e_plain = frame_scores(r)
    e_std = frame_scores(r, mu, sigma)
    return {"S-B": pool(e_plain, 1.0), "S-B+I1": pool(e_plain, q),
            "S-B+I2": pool(e_std, 1.0), "IDNN-R": pool(e_std, q)}
