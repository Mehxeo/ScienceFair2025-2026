"""
Train a simple surrogate model to predict the energy advantage
of the double pendulum over the single pendulum using simulation data.

Creates a dataset by calling `run_simulation` in `pendulum_energy_harvesting.py`,
trains a RandomForestRegressor to predict the advantage factor, and saves
the trained model and dataset.
"""
import os
import csv
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

from pendulum_energy_harvesting import run_simulation


MODES = ["sine", "multi", "random"]


def mode_onehot(mode):
    return [1 if mode == m else 0 for m in MODES]


def generate_dataset(n_samples=200, t_max=60):
    X = []
    y = []
    rows = []
    for i in range(n_samples):
        mode = np.random.choice(MODES)
        seed = np.random.randint(0, 10000)

        # slight variations in initial conditions for diversity
        theta0_single = float(0.05 + 0.15 * np.random.rand())
        theta1_0 = float(0.05 + 0.15 * np.random.rand())
        theta2_0 = float(0.05 + 0.25 * np.random.rand())

        # run simulation (uses provided run_simulation)
        res = run_simulation(mode=mode, t_max=t_max, seed=int(seed), verbose=False)

        energy_single = res['energy_single']['total_energy']
        energy_double = res['energy_double']['total_energy']

        # Avoid division by zero
        advantage = float((energy_double / energy_single) if energy_single != 0 else 0.0)

        features = mode_onehot(mode) + [t_max, theta0_single, theta1_0, theta2_0]

        X.append(features)
        y.append(advantage)

        rows.append([mode, seed, theta0_single, theta1_0, theta2_0, energy_single, energy_double, advantage])

    X = np.array(X)
    y = np.array(y)
    return X, y, rows


def train_and_save(n_samples=200, out_dir="model_artifacts"):
    os.makedirs(out_dir, exist_ok=True)

    print("Generating dataset...")
    X, y, rows = generate_dataset(n_samples=n_samples)

    # Save dataset CSV
    csv_path = os.path.join(out_dir, "dataset.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "seed", "theta0_single", "theta1_0", "theta2_0", "energy_single", "energy_double", "advantage"])
        writer.writerows(rows)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training RandomForestRegressor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    print(f"R2: {r2:.4f}, MSE: {mse:.6f}")

    # Save model
    model_path = os.path.join(out_dir, "advantage_model.joblib")
    joblib.dump(model, model_path)

    print(f"Saved model to {model_path}")
    print(f"Saved dataset to {csv_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train surrogate model for pendulum energy advantage")
    parser.add_argument("--samples", type=int, default=200, help="Number of simulation samples to generate")
    parser.add_argument("--out", type=str, default="model_artifacts", help="Output directory for model and dataset")
    args = parser.parse_args()

    train_and_save(n_samples=args.samples, out_dir=args.out)
