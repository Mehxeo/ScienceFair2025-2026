import csv
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


def load_trial_csv(path: Path):
    energy_single = []
    energy_double = []
    with open(path, 'r', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        # normalize header names -> original header
        norm = {h.strip(): h for h in reader.fieldnames}
        s_key = norm.get('energy_single')
        d_key = norm.get('energy_double')
        if s_key is None or d_key is None:
            raise ValueError(f'CSV missing expected columns: {list(norm.keys())}')
        for row in reader:
            try:
                energy_single.append(float(row[s_key]))
                energy_double.append(float(row[d_key]))
            except Exception:
                # skip malformed rows
                continue
    return np.array(energy_single), np.array(energy_double)


def plot_hist_and_violin(single, double, out_path: Path, bins=30):
    fig, axes = plt.subplots(ncols=2, figsize=(12, 5), constrained_layout=True)

    # Histogram (overlay)
    ax = axes[0]
    ax.hist(single, bins=bins, alpha=0.6, label='Single Pendulum', color='tab:blue', density=True, edgecolor='none')
    ax.hist(double, bins=bins, alpha=0.6, label='Double Pendulum', color='tab:orange', density=True, edgecolor='none')

    # Add KDE curves using gaussian_kde
    try:
        xs = np.linspace(min(single.min(), double.min()), max(single.max(), double.max()), 400)
        kde_s = stats.gaussian_kde(single)
        kde_d = stats.gaussian_kde(double)
        ax.plot(xs, kde_s(xs), color='tab:blue', lw=1.6)
        ax.plot(xs, kde_d(xs), color='tab:orange', lw=1.6)
    except Exception:
        pass

    ax.set_title('Energy Histogram (Density)')
    ax.set_xlabel('Energy (J)')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(linestyle='--', alpha=0.4)

    # Violin plot
    axv = axes[1]
    data = [single, double]
    parts = axv.violinplot(data, showmedians=True)
    colors = ['tab:blue', 'tab:orange']
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_edgecolor(colors[i])
        pc.set_alpha(0.7)
    if 'cmedians' in parts:
        parts['cmedians'].set_color('white')
    axv.set_xticks([1, 2])
    axv.set_xticklabels(['Single Pendulum', 'Double Pendulum'])
    axv.set_title('Energy Distribution (Violin)')
    axv.set_ylabel('Energy (J)')
    axv.grid(axis='y', linestyle='--', alpha=0.4)

    fig.suptitle('Energy Distributions: Single vs Double Pendulum', fontsize=14, weight='bold')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f'Saved distribution figure to {out_path}')


def main():
    parser = argparse.ArgumentParser(description='Plot histogram and violin of energy distributions')
    parser.add_argument('--csv', type=Path, default=Path('model_artifacts') / 'trial_results.csv')
    parser.add_argument('--out', type=Path, default=Path('outputs') / 'energy_distributions.png')
    parser.add_argument('--bins', type=int, default=30)
    args = parser.parse_args()

    single, double = load_trial_csv(args.csv)
    plot_hist_and_violin(single, double, args.out, bins=args.bins)


if __name__ == '__main__':
    main()
