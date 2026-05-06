import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


# Optional: paste your trial-level arrays here. If either list is empty, the
# script loads model_artifacts/trial_results.csv by default.
single_energy = []
double_energy = []


def load_trial_csv(path: Path):
    single = []
    double = []
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        norm = {h.strip(): h for h in reader.fieldnames}
        single_key = norm.get("energy_single")
        double_key = norm.get("energy_double")
        if single_key is None or double_key is None:
            raise ValueError(f"CSV missing energy_single/energy_double columns: {list(norm)}")

        for row in reader:
            try:
                single.append(float(row[single_key]))
                double.append(float(row[double_key]))
            except (TypeError, ValueError):
                continue

    return np.asarray(single, dtype=float), np.asarray(double, dtype=float)


def clean_energy(values, label):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        raise ValueError(f"{label} needs at least two finite trial values.")
    return arr


def kde_curve(values, xs):
    kde = stats.gaussian_kde(values)
    return kde(xs)


def add_curve(ax, xs, ys, color, label):
    ax.plot(xs, ys, color=color, lw=3.5, label=label)
    ax.fill_between(xs, 0, ys, color=color, alpha=0.18)


def plot_unequal_variance(single, double, out_base: Path):
    single = clean_energy(single, "single_energy")
    double = clean_energy(double, "double_energy")

    single_mean = float(np.mean(single))
    double_mean = float(np.mean(double))
    single_sd = float(np.std(single, ddof=1))
    double_sd = float(np.std(double, ddof=1))

    x_min = min(single.min(), double.min())
    x_max = max(single.max(), double.max())
    x_pad = 0.10 * (x_max - x_min) if x_max > x_min else 1.0
    xs = np.linspace(x_min - x_pad, x_max + x_pad, 700)

    single_kde = kde_curve(single, xs)
    double_kde = kde_curve(double, xs)
    y_max = max(single_kde.max(), double_kde.max())

    plt.rcParams.update(
        {
            "font.size": 18,
            "axes.titlesize": 25,
            "axes.labelsize": 20,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 16,
            "font.family": "DejaVu Sans",
        }
    )

    fig, ax = plt.subplots(figsize=(13.5, 8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    single_color = "#1F77B4"
    double_color = "#D55E00"

    add_curve(ax, xs, single_kde, single_color, "Single Pendulum Control")
    add_curve(ax, xs, double_kde, double_color, "Nonlinear Double Pendulum")

    ax.axvline(single_mean, color=single_color, lw=2.5, ls="--")
    ax.axvline(double_mean, color=double_color, lw=2.5, ls="--")

    ax.text(
        single_mean,
        y_max * 0.83,
        f"Mean\nSD = {single_sd:.4g} J",
        color=single_color,
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=single_color, lw=1.4, alpha=0.95),
    )
    ax.text(
        double_mean,
        y_max * 0.66,
        f"Mean\nSD = {double_sd:.4g} J",
        color=double_color,
        ha="center",
        va="top",
        fontsize=14,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=double_color, lw=1.4, alpha=0.95),
    )

    ax.set_title("Unequal Energy Variance Between Systems", fontweight="bold", pad=18)
    ax.set_xlabel("Net Electrical Yield per Trial (J)", labelpad=12)
    ax.set_ylabel("Probability Density", labelpad=6)
    ax.yaxis.set_label_coords(-0.06, 0.5)
    ax.set_ylim(bottom=0, top=y_max * 1.12)
    ax.set_xlim(xs.min(), xs.max())
    ax.grid(axis="y", color="#D0D0D0", lw=1.0, alpha=0.65)
    ax.legend(loc="upper right", frameon=False)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.15, top=0.88)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.4)
    ax.spines["bottom"].set_linewidth(1.4)
    ax.tick_params(width=1.3, length=6)

    out_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_base.with_suffix(".png")
    svg_path = out_base.with_suffix(".svg")
    fig.savefig(png_path, dpi=600, facecolor="white")
    fig.savefig(svg_path, facecolor="white")
    plt.close(fig)

    return {
        "png": png_path,
        "svg": svg_path,
        "single_sd": single_sd,
        "double_sd": double_sd,
        "single_variance": single_sd**2,
        "double_variance": double_sd**2,
        "n_single": int(single.size),
        "n_double": int(double.size),
    }


def main():
    parser = argparse.ArgumentParser(description="Create poster-quality KDE plot of unequal energy variance.")
    parser.add_argument("--csv", type=Path, default=Path("model_artifacts") / "trial_results.csv")
    parser.add_argument("--out-base", type=Path, default=Path("outputs") / "unequal_energy_variance_kde")
    args = parser.parse_args()

    if single_energy and double_energy:
        single, double = single_energy, double_energy
    else:
        single, double = load_trial_csv(args.csv)

    stats_summary = plot_unequal_variance(single, double, args.out_base)
    print(f"Saved PNG: {stats_summary['png']}")
    print(f"Saved SVG: {stats_summary['svg']}")
    print(f"Single n={stats_summary['n_single']}, SD={stats_summary['single_sd']:.6g} J")
    print(f"Double n={stats_summary['n_double']}, SD={stats_summary['double_sd']:.6g} J")


if __name__ == "__main__":
    main()
