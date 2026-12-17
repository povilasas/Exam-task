"""Log-mel features as in the official baseline [3]; cached per valve (plan 4.1). Uses no data statistics."""
import zipfile

import numpy as np
import librosa

from . import config as C
from .data.inventory import read_wav_bytes
from .utils import log

_MEL = None


def mel_basis():
    global _MEL
    if _MEL is None:
        _MEL = librosa.filters.mel(sr=C.SR, n_fft=C.N_FFT, n_mels=C.N_MELS)
    return _MEL


def logmel(x):
    """x: 1-D waveform -> (frames, bands) log-mel in dB, 10*log10(mel power + eps)."""
    S = np.abs(librosa.stft(x, n_fft=C.N_FFT, hop_length=C.HOP, center=True, pad_mode="reflect")) ** 2
    M = mel_basis() @ S
    return (10.0 * np.log10(M + C.EPS)).T.astype(np.float32)


def level_db(x):
    """Clip level L (metric A-1)."""
    return float(10.0 * np.log10(np.mean(np.asarray(x, dtype=np.float64) ** 2) + C.EPS))


def cache_paths(valve):
    d = C.CACHE_DIR
    return {"ch1": d / ("%s_ch1.npy" % valve), "mean8": d / ("%s_mean8.npy" % valve),
            "level": d / ("%s_level.npy" % valve), "files": d / ("%s_files.txt" % valve)}


def build_cache(archive, inv, with_mean8=True):
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for v in C.VALVES:
            p = cache_paths(v)
            if p["ch1"].exists() and p["files"].exists() and (p["mean8"].exists() or not with_mean8):
                continue
            rows = inv[(inv.valve == v) & inv.ok].sort_values(["label", "number"])
            ch1, m8, lev = [], [], []
            for name in rows.member:
                x = read_wav_bytes(zf.read(name))
                ch1.append(logmel(x[:, 0]))
                lev.append(level_db(x[:, 0]))
                if with_mean8:
                    m8.append(np.mean([logmel(x[:, c]) for c in range(C.N_CH)], axis=0))
            np.save(p["ch1"], np.stack(ch1))
            np.save(p["level"], np.array(lev, dtype=np.float32))
            if with_mean8:
                np.save(p["mean8"], np.stack(m8))
            p["files"].write_text("\n".join(rows.file), encoding="utf8")
            log("features cached for %s: %d clips" % (v, len(rows)))


class FeatureStore:
    """Feature arrays of one valve, addressed by file name."""

    def __init__(self, valve, kind="ch1"):
        p = cache_paths(valve)
        self.X = np.load(p[kind], mmap_mode="r")
        self.level = np.load(p["level"])
        self.files = p["files"].read_text(encoding="utf8").split("\n")
        self.index = {f: i for i, f in enumerate(self.files)}

    def get(self, files):
        idx = [self.index[f] for f in files]
        return np.asarray(self.X[idx], dtype=np.float32)

    def get_level(self, files):
        return self.level[[self.index[f] for f in files]]
