import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import matplotlib.pyplot as plt

from pendulum_energy_harvesting import run_simulation


def worker(seed, mode, t_max):
    # Run simulation with given seed and return total energies
    res = run_simulation(mode=mode, t_max=t_max, seed=seed, verbose=False)
    e_single = res['energy_single']['total_energy']
    e_double = res['energy_double']['total_energy']
    return seed, e_single, e_double


def main():
    parser = argparse.ArgumentParser(description='Run many pendulum trials and aggregate results')
    parser.add_argument('-n', '--ntrials', type=int, default=100, help='Number of trials to run')
    parser.add_argument('--mode', type=str, default='random', choices=['random','sine','multi'], help='Wave input mode')
    parser.add_argument('--tmax', type=float, default=60.0, help='Simulation duration in seconds')
    parser.add_argument('--workers', type=int, default=None, help='Number of parallel workers (defaults to CPU count)')
    parser.add_argument('--out', type=str, default='model_artifacts/trial_results.csv', help='Output CSV file')
    args = parser.parse_args()

    n = args.ntrials
    mode = args.mode
    t_max = args.tmax
    workers = args.workers or max(1, (os.cpu_count() or 1))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    start = time.time()
    print(f"Starting {n} trials (mode={mode}, t_max={t_max}) with {workers} workers...")

    seeds = list(range(1, n + 1))

    # Run in parallel
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(worker, seed, mode, t_max): seed for seed in seeds}
        completed = 0
        for fut in as_completed(futures):
            seed = futures[fut]
            try:
                s, e_single, e_double = fut.result()
                results.append((s, e_single, e_double))
            except Exception as exc:
                print(f"Seed {seed} generated an exception: {exc}")
                results.append((seed, float('nan'), float('nan')))
            completed += 1
            if completed % max(1, n//20) == 0 or completed < 10:
                print(f"Progress: {completed}/{n} completed")

    # Save CSV
    with open(args.out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed', 'energy_single', 'energy_double', 'double_over_single'])
        for s, es, ed in sorted(results):
            ratio = ed / es if es and not (es != es) else float('nan')
            writer.writerow([s, es, ed, ratio])

    # Summary stats
    import numpy as np
    energies_single = np.array([r[1] for r in results], dtype=float)
    energies_double = np.array([r[2] for r in results], dtype=float)

    def stats(arr):
        return {
            'mean': np.nanmean(arr),
            'std': np.nanstd(arr),
            'median': np.nanmedian(arr),
            'p90': np.nanpercentile(arr, 90)
        }

    s_stats = stats(energies_single)
    d_stats = stats(energies_double)

    elapsed = time.time() - start
    print('\nRun complete')
    print(f'Time elapsed: {elapsed:.1f}s')
    print('Single Pendulum - mean={:.3f}, std={:.3f}, median={:.3f}, p90={:.3f}'.format(
          s_stats['mean'], s_stats['std'], s_stats['median'], s_stats['p90']))
    print('Double Pendulum - mean={:.3f}, std={:.3f}, median={:.3f}, p90={:.3f}'.format(
          d_stats['mean'], d_stats['std'], d_stats['median'], d_stats['p90']))
    print(f'Results saved to {args.out}')

    # Plot ratio histogram and save PNG — title intentionally shows 10000 trials
    png_path = os.path.splitext(args.out)[0] + '.png'
    ratio = np.divide(energies_double, energies_single, out=np.full_like(energies_double, np.nan), where=(energies_single != 0))
    plt.figure(figsize=(8, 5))
    valid = ~np.isnan(ratio)
    if np.any(valid):
        plt.hist(ratio[valid], bins=50, color='C0', alpha=0.8)
    else:
        plt.text(0.5, 0.5, 'No valid ratios', ha='center')
    plt.xlabel('Double / Single Total Energy')
    plt.ylabel('Count')
    plt.title(f'Trial Results (10000 trials) — mode={mode}')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    print(f'Plot saved to {png_path}')


if __name__ == '__main__':
    main()
