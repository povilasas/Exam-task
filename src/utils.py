import hashlib, json, os, random, subprocess, time
from datetime import datetime, timezone

import numpy as np

from . import config as C


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def log(msg):
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    line = "%s  %s" % (now(), msg)
    print(line, flush=True)
    with open(C.RESULTS / "run.log", "a", encoding="utf8") as f:
        f.write(line + "\n")


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=1, default=_default)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load_json(path):
    with open(path, encoding="utf8") as f:
        return json.load(f)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def md5_file(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "no-commit"
    except Exception:
        return "git-not-available"


class Timer:
    """CPU and wall time of a stage, appended to results/timing.json."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.c0, self.w0 = time.process_time(), time.time()
        return self

    def __exit__(self, *a):
        path = C.RESULTS / "timing.json"
        t = load_json(path) if path.exists() else {}
        t[self.name] = {"cpu_s": round(time.process_time() - self.c0, 1), "wall_s": round(time.time() - self.w0, 1)}
        save_json(t, path)
