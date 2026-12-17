"""Small synthetic archive with the MIMII layout, used only by `python run_all.py --smoke` and tests.
Normal clips: a slowly drifting tone + noise (neighbouring clips similar); abnormal clips add short clicks."""
import io, zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR, N, CH = 16000, 160000, 8


def clip(rng, f0, abnormal):
    t = np.arange(N) / SR
    base = 0.05 * np.sin(2 * np.pi * f0 * t) + 0.02 * rng.standard_normal(N)
    if abnormal:
        for pos in rng.integers(0, N - 400, size=12):
            base[pos:pos + 320] += 0.3 * rng.standard_normal(320) * np.exp(-np.arange(320) / 80)
    x = np.stack([base * (1 + 0.05 * c) + 0.01 * rng.standard_normal(N) for c in range(CH)], axis=1)
    return x.astype(np.float32)


def make(path, n_normal=60, n_abnormal=20, seed=0):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for vid in ("00", "02", "04", "06"):
            f0 = 300 + 50 * int(vid)
            for lab, n in (("normal", n_normal), ("abnormal", n_abnormal)):
                drift = np.cumsum(rng.normal(0, 2, n))
                for i in range(n):
                    buf = io.BytesIO()
                    sf.write(buf, clip(rng, f0 + drift[i], lab == "abnormal"), SR, format="WAV", subtype="PCM_16")
                    zf.writestr("valve/id_%s/%s/%08d.wav" % (vid, lab, i), buf.getvalue())
    return path


if __name__ == "__main__":
    print(make("smoke_data/-6_dB_valve.zip"))
