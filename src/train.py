"""Training on training-normal frames with early stopping on validation-normal loss; residuals for scoring."""
import copy

import numpy as np
import torch

from . import config as C
from .models.networks import build
from .utils import log, set_seed
import time


class Scaler:
    """Per-band standardisation fitted on training-normal clips only (Eq. 3.1)."""

    def __init__(self, X):
        self.m = X.reshape(-1, X.shape[-1]).mean(0)
        self.s = X.reshape(-1, X.shape[-1]).std(0) + 1e-6

    def __call__(self, X):
        return ((X - self.m) / self.s).astype(np.float32)


class Identity:
    def __call__(self, X):
        return X.astype(np.float32)


def _pairs(n_clips, T, span):
    ci, ti = np.meshgrid(np.arange(n_clips), np.arange(T - span + 1), indexing="ij")
    return ci.ravel(), ti.ravel()


def _gather(Xt, ci, ti, offs):
    return Xt[torch.as_tensor(ci)[:, None], torch.as_tensor(ti)[:, None] + torch.as_tensor(offs)[None, :]]


def train(method, cfg, Xtr, Xva, seed, max_epochs=None, patience=None, early_stop=True, log_rows=None, tag=None):
    """Xtr, Xva: (clips, T, F) already scaled. Returns the trained model (best epoch)."""
    set_seed(seed)
    t0 = time.time()
    model = build(method, cfg)
    offs = model.offsets()
    span = len(offs)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    lossf = torch.nn.MSELoss()
    Xt = torch.from_numpy(np.ascontiguousarray(Xtr))
    ci, ti = _pairs(Xtr.shape[0], Xtr.shape[1], span)
    rng = np.random.default_rng(seed)
    have_val = Xva is not None and len(Xva) > 0
    if have_val:
        Xv = torch.from_numpy(np.ascontiguousarray(Xva))
        vci, vti = _pairs(Xva.shape[0], Xva.shape[1], span)
        sel = rng.permutation(len(vci))[: C.VAL_LOSS_PAIRS]
        vci, vti = vci[sel], vti[sel]
    max_epochs = max_epochs or C.MAX_EPOCHS
    patience = patience or C.PATIENCE
    best, best_state, bad = np.inf, None, 0
    bs = cfg["batch"]
    for ep in range(max_epochs):
        model.train()
        perm = rng.permutation(len(ci))
        tot, n = 0.0, 0
        for k in range(0, len(perm), bs):
            b = perm[k:k + bs]
            x, y = model.split(_gather(Xt, ci[b], ti[b], offs))
            loss = lossf(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b); n += len(b)
        tr_loss = tot / n
        va_loss = np.nan
        if have_val:
            model.eval()
            with torch.no_grad():
                vl, vn = 0.0, 0
                for k in range(0, len(vci), 4096):
                    x, y = model.split(_gather(Xv, vci[k:k + 4096], vti[k:k + 4096], offs))
                    vl += lossf(model(x), y).item() * len(x); vn += len(x)
                va_loss = vl / vn
        if log_rows is not None:
            log_rows.append(dict(tag or {}, epoch=ep + 1, train_loss=tr_loss, val_loss=va_loss))
        if early_stop and have_val:
            if va_loss < best - 1e-7:
                best, best_state, bad = va_loss, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    log("    trained %s %s: %d epochs, best val loss %.4f, %.0f s" % (
        method, " ".join("%s=%s" % kv for kv in (tag or {}).items() if kv[0] != "method"), ep + 1, best, time.time() - t0))
    return model


@torch.no_grad()
def residuals(model, X, batch_clips=32):
    """Squared-error frame scores before pooling.
    IDNN: returns r (clips, T', F) prediction errors of the middle frames.
    AE: returns r (clips, W, n*F) reconstruction errors of each window."""
    offs = model.offsets()
    span = len(offs)
    out = []
    Xt = torch.from_numpy(np.ascontiguousarray(X))
    T = X.shape[1]
    for k in range(0, len(X), batch_clips):
        xb = Xt[k:k + batch_clips]
        nb = xb.shape[0]
        ci, ti = _pairs(nb, T, span)
        x, y = model.split(_gather(xb, ci, ti, offs))
        r = (y - model(x)).reshape(nb, T - span + 1, -1)
        out.append(r.numpy())
    return np.concatenate(out)
