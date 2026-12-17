# Anomaly detection on MIMII valve sounds (−6 dB): IDNN-R vs published methods

Final examination code for *Industrial machine anomaly detection from MIMII valve sounds* (P. Vorošilinas, KTfmu-26, VILNIUS TECH).
It compares a loudness reference (S0), the MIMII dense autoencoder (S-A), IDNN (S-B), image transfer learning with ResNet34 + GMM (S-C)
and the proposed IDNN-R (top-q pooling + standardised residuals), all on one block-split test set.

## Requirements

* Python 3.13, about 12 GB free disk (8.0 GB archive + 1.5 GB feature cache), internet for the first run.
* Packages: see `requirements.txt` (pinned with `pip freeze`). Install with
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` and
  `pip install numpy scipy pandas scikit-learn librosa soundfile matplotlib requests pytest`.

## Data

`python run_all.py` downloads `-6_dB_valve.zip` (8.0 GB) from Zenodo record
[3384388](https://zenodo.org/records/3384388) (MIMII, version public 1.0) into `data/`, checks its MD5 sum against the
Zenodo API and reads the WAV files directly from the archive. To download by hand, put the file at `data/-6_dB_valve.zip`;
the MD5 check still runs. The dataset is not part of this repository.

## Reproduce the main comparison

```
python run_all.py
```

The run takes several hours on a laptop CPU (tuning ≈ 160 network trainings, final runs ≈ 140) and can be stopped and
restarted: each stage writes its output to `results/` and is skipped when that output exists.
Commit the code **before** the first run: `results/frozen.json` records the commit hash, and check V13 fails without it.

Optional quick test on synthetic data (≈ 2 min, creates 0.8 GB in `smoke_data/`): `python run_all.py --smoke`.
Unit checks only: `python -m pytest -q`.

## Outputs (`results/`)

| File | Content |
| --- | --- |
| `MANIFEST.json`, `inventory.csv` | archive MD5, access date, counts, excluded files |
| `split_seed*.csv`, `split_random.csv`, `split_fingerprints.json` | splits and SHA-256 fingerprints |
| `audit.json`, `figs/fig_a3_*.png`, `figs/fig_a4_*.png` | dataset audits A1–A4 |
| `tuning_record.csv`, `tuning_q.csv`, `frozen.json` | every tuning trial, q tuning, frozen settings |
| `scores_R1.csv` … `scores_R5.csv` | every clip score of every run |
| `checks.json`, `pytest.txt` | checks V1–V14 |
| `tables/*.csv`, `figs/*.png`, `summary.json` | numbers, tables and figures used in the report |
| `timing.json`, `run.log` | CPU time per stage, full log |

## Layout

```
run_all.py                one command for the whole study
src/config.py             all fixed settings and search spaces
src/data/                 download.py, inventory.py, split.py
src/features.py           log-mel cache (baseline settings)
src/audit.py              audits A1–A4
src/models/               networks.py (S-A, S-B), image_gmm.py (S-C)
src/train.py, scoring.py  training with early stopping; mean, top-q and standardised scores
src/experiment.py         tuning and runs R1–R5
src/evaluate.py           freezing and the guarded test loader
src/metrics.py, stats.py  metrics, block bootstrap, hypothesis decisions, error analysis
src/report.py             tables and figures
tests/                    unit checks (V3, V7, V9–V12, V14)
tools/make_synthetic_data.py  synthetic archive for the smoke test
```

## Sources

Dataset: Purohit et al. 2019, MIMII Dataset, DCASE 2019 Workshop, https://doi.org/10.33682/m76f-d618.
Log-mel settings and S-A follow the official baseline https://github.com/MIMII-hitachi/mimii_baseline.
S-B follows Suefusa et al. 2020, https://doi.org/10.1109/ICASSP40776.2020.9054344.
S-C follows Müller et al. 2021, https://doi.org/10.5220/0010185800490056, with torchvision's ImageNet ResNet34.
Code written with the help of Claude (Anthropic); see the AI use record in the report.
