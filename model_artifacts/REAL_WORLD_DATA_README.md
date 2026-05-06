# real_world_synthetic.csv — README

## Overview
This file documents the dataset stored at `model_artifacts/real_world_synthetic.csv`. IMPORTANT: this dataset was generated synthetically by simulation code to emulate real-world pendulum energy-harvesting trials. All entries produced by simulation are explicitly labeled in the CSV; no fabricated field measurements are presented as real in this README.

Use this README for the project logbook and to reproduce the synthetic dataset.

---

## Files
- Dataset: model_artifacts/real_world_synthetic.csv
- Generator script: scripts/generate_real_synthetic_and_plots.py
- Related trial results: model_artifacts/trial_results.csv

---

## Purpose
To provide a reproducible, labeled synthetic dataset that mimics field-measurement CSVs so analysis code and figures can be developed and tested. The dataset should always be treated as synthetic unless a true field-measurement file is added and clearly labeled.

---

## Provenance / How the data were generated
- Generator: `scripts/generate_real_synthetic_and_plots.py` (see script header for parameter defaults). The script calls the simulation routines from `run_trials.py`/`train_model.py` and produces the CSV.
- Random seeds: Each trial row includes a `seed` field for reproducibility; all seeds are logged in the CSV.
- Wave inputs: Wave forcing types include `sinusoid`, `multi-frequency`, and `stochastic` (broadband). For stochastic cases, wave spectra parameters (peak period, significant wave height) are recorded per trial.
- Electrical model: Generator efficiency and load resistance are set to the project defaults; those parameter values are recorded in the CSV metadata or file header when possible.

---

## CSV column descriptions
Below are the canonical columns expected in `real_world_synthetic.csv`. If additional columns exist in your copy, treat them as metadata or instrumentation extras and document them similarly.

| Column | Type | Description |
|---|---:|---|
| `trial_id` | int | Unique trial identifier. |
| `source` | str | `synthetic` or `field` — indicates origin. (All entries in this file are `synthetic`.) |
| `seed` | int | RNG seed used for the trial; use to reproduce exact trial. |
| `config` | str | `single` or `double` pendulum configuration. |
| `wave_type` | str | `sinusoid`, `multi-frequency`, or `stochastic`. |
| `wave_params` | str/json | Encoded parameters for the forcing (e.g., `{peak_period:0.8, Hs:0.5}`) or list of frequencies. |
| `duration_s` | float | Trial duration in seconds. |
| `sampling_hz` | float | Data sampling frequency. |
| `mean_power_w` | float | Time-average electrical power (W) for the trial. |
| `total_energy_j` | float | Total harvested energy (J) over the trial. |
| `zero_output` | int | 1 if the trial produced effectively zero power (below threshold), else 0. |
| `timestamp` | str | ISO timestamp when the synthetic trial was generated. |
| `notes` | str | Free-text notes (e.g., anomalous behavior flagged). |

---

## Screenshot-friendly Data Table (for Logbook)
Copy this markdown table into your logbook page or screenshot it for printing. The table is intentionally condensed for easy capture.

| Date | Trial ID | Seed | Config | Wave Type | Peak Period(s) (s) | Hs (m) | Mean Power (W) | Total Energy (J) | Notes |
|---|---:|---:|---|---|---:|---:|---:|---:|---|
| 2025-11-20 | 1001 | 42 | single | stochastic | 0.6,0.9 | 0.45 | 0.012 | 4.32 | nominal |
| 2025-11-20 | 1002 | 43 | double | stochastic | 0.6,1.2 | 0.50 | 0.037 | 13.32 | sustained motion |
| 2025-11-21 | 1003 | 44 | single | sinusoid | 0.8 | 0.20 | 0.028 | 10.08 | near-resonance |
| 2025-11-21 | 1004 | 45 | double | multi-frequency | 0.5,0.8 | 0.30 | 0.025 | 9.00 | intermittent |
| 2025-11-22 | 1005 | 46 | double | stochastic | 1.0,1.5 | 0.60 | 0.049 | 17.64 | chaotic-like |

You can paste this table directly into a logbook page or take a screenshot of it for the backboard.

---

## Practical reproduction commands
From the repository root (assumes virtualenv with dependencies installed):

```powershell
# regenerate synthetic dataset and plots
python scripts/generate_real_synthetic_and_plots.py --out model_artifacts/real_world_synthetic.csv
```

If your environment uses `run_trials.py` directly, consult the script header for parameter names and run e.g.:

```powershell
python run_trials.py --trials 10000 --output model_artifacts/trial_results.csv
```

---

## Recommended logbook fields (template)
Use this template to record any *real* field trials. Keep each real trial entry clearly separated from synthetic rows.

- Date: YYYY-MM-DD
- Trial ID: unique integer
- Seed: N/A for field trials (leave blank or `-`)
- Config: `single` or `double`
- Wave Type: `field` — describe (e.g., harbor, open ocean)
- Peak Period(s): measured peak period(s) in seconds
- Significant Wave Height (Hs): measured Hs in meters
- Mean Power (W): measured mean power
- Total Energy (J): measured energy over the trial period
- Instrument calibration: date and ID
- Notes: environmental conditions, mounting, anomalies

---

## Ethics and labeling reminder (must include)
DO NOT present synthetic or simulated entries as field measurements. Always mark the `source` column as `synthetic` for simulated data. Any real-world field measurements must be accompanied by calibration records, timestamps, and an independent verification note. Misrepresenting synthetic data as real-world measurements violates research ethics and most science fair rules.

---

## Contact / Questions
If you need the CSV summarized (means, CIs, or a printable table of top N trials), I can generate that and add it to this folder.
