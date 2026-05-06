from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path as _P
# ensure repo root is on sys.path so we can import local modules
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from pendulum_energy_harvesting import run_simulation


def pick_seeds(csv_path: Path, mode='double'):
    rows = []
    with open(csv_path, 'r', encoding='utf-8') as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            return []
        # normalize headers by stripping whitespace
        hdr = [h.strip() for h in header]
        # map indices
        try:
            i_seed = hdr.index('seed')
            i_es = hdr.index('energy_single')
            i_ed = hdr.index('energy_double')
        except ValueError:
            # if expected headers not found, try lowercase matching
            hdr_l = [h.lower() for h in hdr]
            i_seed = hdr_l.index('seed')
            i_es = hdr_l.index('energy_single')
            i_ed = hdr_l.index('energy_double')
        for row in reader:
            if not row or len(row) <= max(i_seed, i_es, i_ed):
                continue
            try:
                seed = int(row[i_seed].strip())
                es = float(row[i_es].strip())
                ed = float(row[i_ed].strip())
                rows.append({'seed': seed, 'es': es, 'ed': ed})
            except Exception:
                continue
    if not rows:
        raise RuntimeError('No rows found in CSV')

    # choose by double energy (sustained = high, collapse = low)
    rows_sorted = sorted(rows, key=lambda x: x['ed'])
    low = rows_sorted[0]['seed']
    high = rows_sorted[-1]['seed']
    return low, high


def plot_time_series(seed_low, seed_high, mode='random', t_max=60, out_path=Path('outputs') / 'sustained_vs_collapse.png'):
    # run simulations for both seeds
    r_low = run_simulation(mode=mode, t_max=t_max, seed=seed_low, verbose=False)
    r_high = run_simulation(mode=mode, t_max=t_max, seed=seed_high, verbose=False)

    es_low = r_low['energy_single']
    ed_low = r_low['energy_double']
    es_high = r_high['energy_single']
    ed_high = r_high['energy_double']

    t = es_low['time']

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)

    # Low-energy example (collapse)
    axes[0, 0].plot(t, es_low['power'], color='tab:blue', label='Single Power')
    axes[0, 0].plot(t, ed_low['power'], color='tab:orange', label='Double Power')
    axes[0, 0].set_title(f'Seed {seed_low} — Low Total Energy (Collapse)')
    axes[0, 0].set_ylabel('Power (W)')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # High-energy example (sustained)
    axes[0, 1].plot(t, es_high['power'], color='tab:blue', label='Single Power')
    axes[0, 1].plot(t, ed_high['power'], color='tab:orange', label='Double Power')
    axes[0, 1].set_title(f'Seed {seed_high} — High Total Energy (Sustained)')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # Cumulative energy plots
    dt = t[1] - t[0]
    cum_es_low = np.cumsum(es_low['power']) * dt
    cum_ed_low = np.cumsum(ed_low['power']) * dt
    cum_es_high = np.cumsum(es_high['power']) * dt
    cum_ed_high = np.cumsum(ed_high['power']) * dt

    axes[1, 0].plot(t, cum_es_low, color='tab:blue', label='Single Cumulative')
    axes[1, 0].plot(t, cum_ed_low, color='tab:orange', label='Double Cumulative')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Cumulative Energy (J)')
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(t, cum_es_high, color='tab:blue', label='Single Cumulative')
    axes[1, 1].plot(t, cum_ed_high, color='tab:orange', label='Double Cumulative')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend()

    fig.suptitle('Sustained Motion vs Collapse — Representative Trials', fontsize=14, weight='bold')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor='white')
    plt.close(fig)
    print(f'Saved sustained vs collapse figure to {out_path}')


def main():
    csv_path = Path('model_artifacts') / 'trial_results.csv'
    low, high = pick_seeds(csv_path)
    plot_time_series(low, high)


if __name__ == '__main__':
    main()
