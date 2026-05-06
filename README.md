# Pendulum Energy Harvesting — Training a Surrogate Model

This workspace contains a physics simulation (`pendulum_energy_harvesting.py`) comparing
single vs double pendulum energy harvesting. `train_model.py` generates a dataset by
calling the simulator, trains a RandomForestRegressor to predict the double-vs-single
advantage factor, and saves the model and dataset.

Quick start:

1. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Run training (default 200 samples):

```powershell
python train_model.py --samples 200 --out model_artifacts
```

3. Outputs:
- `model_artifacts/advantage_model.joblib` — trained model
- `model_artifacts/dataset.csv` — generated dataset

Notes:
- The training script uses `run_simulation` from `pendulum_energy_harvesting.py`.
- If you want a different target or more features, edit `train_model.py`.
