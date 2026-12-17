"""All fixed settings of the study. Nothing here is fitted to data."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
RESULTS = ROOT / "results"

ZENODO_RECORD = "3384388"
ZENODO_API = "https://zenodo.org/api/records/" + ZENODO_RECORD
ARCHIVE = "-6_dB_valve.zip"

VALVES = ["id_00", "id_02", "id_04", "id_06"]
# published clip counts (normal, abnormal) per valve, checked by V4
PUBLISHED_COUNTS = {"id_00": (991, 119), "id_02": (708, 120), "id_04": (1000, 120), "id_06": (992, 120)}

SR = 16000
N_SAMPLES = 160000
N_CH = 8
N_FFT = 1024
HOP = 512
N_MELS = 64
N_FRAMES = 313
EPS = 1e-12

BLOCK_NORMAL = 20
BLOCK_FAULT = 10
NORMAL_FRAC = (0.7, 0.1, 0.2)      # train / val / test share of normal blocks
FAULT_VAL_FRAC = 0.3               # share of fault blocks for validation

SEEDS = [0, 1, 2, 3, 4]
SPLIT_SEEDS = [0, 1, 2]
TUNE_SEED = 0
N_TUNE = 20
SAMPLER_SEED = 0
Q_GRID = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
AE_SPACE = {"frames": [3, 5, 7], "hidden": [32, 64, 128], "bottleneck": [4, 8, 16],
            "lr": [3e-4, 1e-3, 3e-3], "batch": [256, 512]}
IDNN_SPACE = {"context": [2, 4, 6], "hidden": [32, 64, 128], "bottleneck": [8, 16, 32],
              "lr": [3e-4, 1e-3, 3e-3], "batch": [256, 512]}
GMM_SPACE = {"pca": [32, 64, 128], "components": [1, 2, 4, 8], "covariance": ["full", "diag"]}

MAX_EPOCHS = 100
PATIENCE = 5
VAL_LOSS_PAIRS = 20000             # validation-normal frames used for the early-stopping loss
OFFICIAL_EPOCHS = 50               # official baseline protocol (V8)
OFFICIAL_BATCH = 512

PATCHES = 4                        # image method: patches of 64 frames
PATCH_FRAMES = 64
IMAGE_WEIGHTS = "IMAGENET1K_V1"

THRESH_Q = 0.95
PI_D = [0.001, 0.01, 0.05]
CLIPS_PER_DAY = 8640
B_BOOT = 2000
BOOT_SEED = 12345
PUBLISHED_AUC_S_A = 0.53           # valve, -6 dB, mean over public IDs (V8 target)
V8_TOL = 0.05

SMOKE = False


def apply_smoke():
    """Tiny settings for a fast end-to-end test on synthetic data."""
    global SEEDS, SPLIT_SEEDS, N_TUNE, Q_GRID, MAX_EPOCHS, OFFICIAL_EPOCHS, B_BOOT, GMM_SPACE
    global IMAGE_WEIGHTS, SMOKE, VAL_LOSS_PAIRS, PATIENCE, BLOCK_NORMAL, BLOCK_FAULT
    SMOKE = True
    BLOCK_NORMAL = 5          # synthetic archive has only 60 normal and 20 abnormal clips per valve
    BLOCK_FAULT = 5
    SEEDS = [0, 1]
    SPLIT_SEEDS = [0, 1]
    N_TUNE = 2
    Q_GRID = [0.1, 1.0]
    MAX_EPOCHS = 3
    PATIENCE = 2
    OFFICIAL_EPOCHS = 2
    B_BOOT = 50
    VAL_LOSS_PAIRS = 2000
    GMM_SPACE = {"pca": [8], "components": [1, 2], "covariance": ["diag"]}
    IMAGE_WEIGHTS = None
