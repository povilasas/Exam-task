"""Freezing of settings and the guarded test loader (V3, V13)."""
import json

from . import config as C
from .utils import git_commit, load_json, log, now, save_json, sha256_text

FROZEN = lambda: C.RESULTS / "frozen.json"
TEST_LOG = lambda: C.RESULTS / "test_reads.json"


class TestSetLocked(RuntimeError):
    pass


def freeze(settings):
    body = json.dumps(settings, sort_keys=True)
    rec = {"settings": settings, "sha256": sha256_text(body), "commit": git_commit(), "time": now()}
    save_json(rec, FROZEN())
    log("settings frozen, hash %s, commit %s" % (rec["sha256"][:12], rec["commit"]))
    return rec


def frozen():
    if not FROZEN().exists():
        raise TestSetLocked("frozen.json does not exist: the test set cannot be read before freezing")
    return load_json(FROZEN())


def guard_test(split):
    """Return the test rows of a split; refuses before freezing and logs the first read (V13)."""
    frozen()
    path = TEST_LOG()
    if not path.exists():
        save_json({"first_test_read": now()}, path)
    return split[split.partition == "test"]
