from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


def load_trial_csv(path: Path):
    singles = []
    doubles = []
    with open(path, 'r', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        norm = {h.strip(): h for h in reader.fieldnames}
        s_key = norm.get('energy_single')
        d_key = norm.get('energy_double')
        if s_key is None or d_key is None:
            raise ValueError('CSV missing expected energy columns')
        for row in reader:
            try:
                singles.append(float(row[s_key]))
                doubles.append(float(row[d_key]))
            except Exception:
                continue
    return np.array(singles), np.array(doubles)


def mean_and_ci(data, ci=0.95):
    n = data.size
    mean = np.mean(data)
    sem = np.std(data, ddof=1) / np.sqrt(n)
    if n > 1:
        h = sem * stats.t.ppf((1 + ci) / 2., n - 1)
    else:
        h = 0.0
    return mean, h


def plot_error_bars(single, double, out_path: Path):
    means = []
    errs = []
    for arr in (single, double):
        m, h = mean_and_ci(arr, ci=0.95)
        means.append(m)
        errs.append(h)

    labels = ['Single Pendulum', 'Double Pendulum']
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.bar(x, means, yerr=errs, capsize=8, color=['tab:blue', 'tab:orange'], edgecolor='k', alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Mean Energy (J)')
    ax.set_title('Mean Energy ± 95% CI')
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    # t-test (Welch)
    tstat, pval = stats.ttest_ind(single, double, equal_var=False)
    # ratio
    ratio = np.mean(double) / np.mean(single) if np.mean(single) != 0 else np.nan
    p_text = 'p < 0.001' if pval < 0.001 else f'p = {pval:.3g}'
    ann = f'Double / Single = {ratio:.2f}\n{p_text}'
    ax.text(0.02, 0.95, ann, transform=ax.transAxes, va='top', bbox=dict(boxstyle='round', fc='white', ec='0.5', alpha=0.9))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f'Saved error-bar figure to {out_path}')


def main():
    parser = argparse.ArgumentParser(description='Plot small uncertainty/error-bar figure for energies')
    parser.add_argument('--csv', type=Path, default=Path('model_artifacts') / 'trial_results.csv')
    parser.add_argument('--out', type=Path, default=Path('outputs') / 'energy_errorbars.png')
    args = parser.parse_args()

    single, double = load_trial_csv(args.csv)
    plot_error_bars(single, double, args.out)


if __name__ == '__main__':
    main()
