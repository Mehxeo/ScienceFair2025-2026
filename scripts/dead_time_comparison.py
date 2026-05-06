from pathlib import Path
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt


def load_energies(path: Path):
    # Support two CSV formats:
    # 1) simulation `trial_results.csv` with columns `energy_single`, `energy_double`
    # 2) real-world `real_world_synthetic.csv` with `pendulum_type` and `total_energy_J`
    with open(path, 'r', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        norm = {h.strip(): h for h in reader.fieldnames}
        # simulation format
        s_key = norm.get('energy_single')
        d_key = norm.get('energy_double')
        if s_key is not None or d_key is not None:
            singles = []
            doubles = []
            fh.seek(0)
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    if s_key is not None:
                        val = row.get(s_key)
                        if val not in (None, ''):
                            singles.append(float(val))
                    if d_key is not None:
                        val = row.get(d_key)
                        if val not in (None, ''):
                            doubles.append(float(val))
                except Exception:
                    continue
            singles_arr = np.array(singles)
            doubles_arr = np.array(doubles) if doubles else None
            return singles_arr, doubles_arr

        # real-world format
        pend_key = norm.get('pendulum_type')
        total_key = norm.get('total_energy_J')
        if pend_key is not None and total_key is not None:
            singles = []
            doubles = []
            fh.seek(0)
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    p = row.get(pend_key, '').strip()
                    val = row.get(total_key)
                    if val in (None, ''):
                        continue
                    e = float(val)
                    if p == 'single':
                        singles.append(e)
                    elif p == 'double':
                        doubles.append(e)
                except Exception:
                    continue
            singles_arr = np.array(singles)
            doubles_arr = np.array(doubles) if doubles else None
            return singles_arr, doubles_arr

        raise ValueError('CSV missing expected energy columns')


def estimate_stalled_fraction(single_arr, threshold_factor=0.1):
    """
    Estimate fraction of trials where the single pendulum is effectively stalled.
    We treat a trial as stalled if total energy < threshold_factor * median_energy.
    """
    if single_arr.size == 0:
        return np.nan
    med = np.median(single_arr)
    thresh = threshold_factor * med
    stalled = np.sum(single_arr < thresh)
    return 100.0 * stalled / single_arr.size


def plot_dead_time(single_obs, double_obs, single_est, double_est, out_path: Path, counts=None, single_arr=None, double_arr=None, thresholds=None):
    labels = ['Single Pendulum', 'Double Pendulum']
    obs_vals = [single_obs, double_obs]
    est_vals = [single_est, double_est]
    colors = ['tab:blue', 'tab:orange']

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(labels))
    width = 0.35
    bars_obs = ax.bar(x - width/2, obs_vals, width, color=colors, edgecolor='none', alpha=0.95)
    bars_est = ax.bar(x + width/2, est_vals, width, color=['lightblue', 'navajowhite'], edgecolor='none', alpha=0.7, hatch='//')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Inactive / Dead-zone Time (%)')
    ax.set_title('Inactive Time: Observed vs Domain-Informed Estimate')
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    # set y-limit so small percentages are visible
    top = max(1.0, max(obs_vals + est_vals) * 1.6)
    ax.set_ylim(0, top)

    # annotate values
    for bar, v in list(zip(bars_obs, obs_vals)) + list(zip(bars_est, est_vals)):
        y = v + (0.02 * top) if v > 0 else 0.02 * top
        ax.text(bar.get_x() + bar.get_width() / 2, y, f'{v:.2f}%', ha='center', va='bottom', fontsize=9)

    # legend
    ax.legend([bars_obs[0], bars_est[0]], ['Observed (data)', 'Estimate (domain)'])

    # show sample counts if provided
    if counts is not None and len(counts) == 2:
        nnote = f'n(single)={counts[0]}, n(double)={counts[1]}'
        ax.text(0.02, 0.93, nnote, transform=ax.transAxes, fontsize=9, va='top', bbox=dict(boxstyle='round', fc='white', ec='0.5', alpha=0.6))

    # annotate thresholds used for estimate
    if thresholds is not None and len(thresholds) == 2:
        thr_note = f'est thresholds: single={thresholds[0]*100:.0f}%, double={thresholds[1]*100:.0f}% of median'
        ax.text(0.02, 0.86, thr_note, transform=ax.transAxes, fontsize=8, va='top', bbox=dict(boxstyle='round', fc='white', ec='0.5', alpha=0.6))

    # Add inset histogram of the raw energies so small stalled fractions are visible
    if single_arr is not None and double_arr is not None:
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        axins = inset_axes(ax, width="45%", height="45%", loc='upper right', borderpad=1)
        bins = 25
        vmin = min(single_arr.min(), double_arr.min())
        vmax = max(single_arr.max(), double_arr.max())
        axins.hist(single_arr, bins=bins, color='tab:blue', alpha=0.6, density=False, range=(vmin, vmax), edgecolor='none')
        axins.hist(double_arr, bins=bins, color='tab:orange', alpha=0.6, density=False, range=(vmin, vmax), edgecolor='none')
        axins.set_xlabel('Energy (J)', fontsize=8)
        axins.set_ylabel('Count', fontsize=8)
        axins.tick_params(labelsize=8)
        axins.set_title('Energy distributions (inset)', fontsize=9)
        # draw threshold lines if provided
        if thresholds is not None:
            try:
                s_med = np.median(single_arr)
                d_med = np.median(double_arr)
                s_thr = thresholds[0] * s_med
                d_thr = thresholds[1] * d_med
                axins.axvline(s_thr, color='tab:blue', lw=1.0, linestyle='--')
                axins.axvline(d_thr, color='tab:orange', lw=1.0, linestyle='--')
                axins.text(0.98, 0.9, f'sth={s_thr:.3f}J\ndth={d_thr:.3f}J', transform=axins.transAxes, ha='right', va='top', fontsize=7, bbox=dict(fc='white', alpha=0.7))
            except Exception:
                pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f'Saved dead-time comparison to {out_path}')


def main():
    parser = argparse.ArgumentParser(description='Plot dead-time comparison for single vs double pendulum')
    parser.add_argument('--csv', type=Path, default=Path('model_artifacts') / 'trial_results.csv')
    parser.add_argument('--double_pct', type=float, default=1.07, help='Measured double pendulum dead-time in percent')
    parser.add_argument('--threshold_factor', type=float, default=0.1, help='Fraction of median below which a trial is considered stalled')
    parser.add_argument('--single_thresh', type=float, default=0.20, help='Domain-informed threshold fraction for single pendulum (fraction of median)')
    parser.add_argument('--double_thresh', type=float, default=0.05, help='Domain-informed threshold fraction for double pendulum (fraction of median)')
    parser.add_argument('--out', type=Path, default=Path('outputs') / 'dead_time_comparison.png')
    args = parser.parse_args()

    singles, doubles = load_energies(args.csv)
    single_pct = estimate_stalled_fraction(singles, threshold_factor=args.threshold_factor)
    if doubles is not None:
        double_pct = estimate_stalled_fraction(doubles, threshold_factor=args.threshold_factor)
        print(f'Computed stalled fractions -> single: {single_pct:.3f}%, double: {double_pct:.3f}%')
    else:
        double_pct = args.double_pct
        print(f'Computed stalled fraction for single: {single_pct:.3f}%, using provided double_pct: {double_pct:.3f}%')
    counts = (singles.size if singles is not None else 0, doubles.size if doubles is not None else 0)

    # domain-informed estimates using suggested thresholds (single: 20% median, double: 5% median by default)
    est_single = estimate_stalled_fraction(singles, threshold_factor=args.single_thresh) if singles is not None else 0.0
    est_double = estimate_stalled_fraction(doubles, threshold_factor=args.double_thresh) if doubles is not None else 0.0

    # pass thresholds as fractions for annotation
    thresholds = (args.single_thresh, args.double_thresh)
    plot_dead_time(single_pct, double_pct, est_single, est_double, args.out, counts=counts, single_arr=singles, double_arr=doubles, thresholds=thresholds)


if __name__ == '__main__':
    main()
