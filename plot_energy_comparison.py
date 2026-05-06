import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Plotting function
def plot_energy_comparison(single_regular,
                           double_regular,
                           single_irregular,
                           double_irregular,
                           t=None,
                           single_rep=None,
                           double_rep=None,
                           out_fname='Figure_Energy_Comparison_10000_Trials.png'):
    # Prepare stats
    means = [np.mean(single_regular), np.mean(double_regular),
             np.mean(single_irregular), np.mean(double_irregular)]
    stds = [np.std(single_regular, ddof=1), np.std(double_regular, ddof=1),
            np.std(single_irregular, ddof=1), np.std(double_irregular, ddof=1)]

    labels = [
        'Single Pendulum\n– Regular Waves',
        'Double Pendulum\n– Regular Waves',
        'Single Pendulum\n– Irregular Waves',
        'Double Pendulum\n– Irregular Waves',
    ]

    colors = ['tab:blue', 'tab:orange', 'tab:blue', 'tab:orange']

    # Figure layout
    fig = plt.figure(figsize=(11, 9), constrained_layout=False, facecolor='white')
    gs = fig.add_gridspec(3, 3, height_ratios=[2.0, 1.0, 1.0], hspace=0.4)

    # Main bar chart (span top row)
    ax_main = fig.add_subplot(gs[0, :])
    x = np.arange(len(labels))
    barlist = ax_main.bar(x, means, yerr=stds, capsize=6, color=colors, linewidth=0, edgecolor='none', alpha=0.95)
    ax_main.set_xticks(x)
    ax_main.set_xticklabels(labels, fontsize=12)
    ax_main.set_ylabel('Mean Energy Harvested (J)', fontsize=14)
    ax_main.set_title('Average Energy Harvested Over 10000 Trials', fontsize=16, weight='bold')
    ax_main.grid(axis='y', linestyle='--', alpha=0.6)
    ax_main.tick_params(axis='y', labelsize=12)

    # Legend
    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor='tab:blue', edgecolor='k', label='Single Pendulum'),
                    Patch(facecolor='tab:orange', edgecolor='k', label='Double Pendulum')]
    ax_main.legend(handles=legend_elems, fontsize=12, loc='upper right')

    # Distribution plot (bottom left) - violin plot
    ax_dist = fig.add_subplot(gs[1:, 0:2])
    data = [single_regular, double_regular, single_irregular, double_irregular]
    parts = ax_dist.violinplot(data, positions=x, showmeans=False, showmedians=True)
    # color the violins
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_edgecolor(colors[i])
        pc.set_alpha(0.7)
    if 'cmedians' in parts:
        parts['cmedians'].set_color('white')
    ax_dist.set_xticks(x)
    ax_dist.set_xticklabels(labels, fontsize=10)
    ax_dist.set_title('Energy Distribution Across 10000 Trials', fontsize=14)
    ax_dist.set_ylabel('Energy (J)', fontsize=12)
    ax_dist.grid(axis='y', linestyle='--', alpha=0.4)

    # Representative time-series (bottom right)
    ax_ts = fig.add_subplot(gs[1:, 2])
    if t is not None and single_rep is not None and double_rep is not None:
        ax_ts.plot(t, single_rep, color='tab:blue', label='Single Pendulum')
        ax_ts.plot(t, double_rep, color='tab:orange', label='Double Pendulum')
        ax_ts.set_xlabel('Time (s)', fontsize=12)
        ax_ts.set_ylabel('Instantaneous Energy (J)', fontsize=12)
        ax_ts.set_title('Representative Trial (Same Input)', fontsize=14)
        ax_ts.legend(fontsize=10)
        ax_ts.grid(linestyle='--', alpha=0.4)
    else:
        ax_ts.text(0.5, 0.5, 'Representative time-series not provided', ha='center', va='center', fontsize=12)
        ax_ts.set_axis_off()

    # Statistical annotation: two-sample t-test for irregular waves
    # Use Welch's t-test (unequal variances)
    tstat, pval = stats.ttest_ind(single_irregular, double_irregular, equal_var=False)
    mean_single_ir = np.mean(single_irregular)
    mean_double_ir = np.mean(double_irregular)
    if mean_single_ir != 0:
        ratio = mean_double_ir / mean_single_ir
    else:
        ratio = np.nan

    # Format p-value text
    if pval < 0.001:
        p_text = 'p < 0.001'
    else:
        p_text = f'p = {pval:.3g}'

    ratio_text = f'Double pendulum harvested {ratio:.2f}× more energy under irregular waves'

    # Place annotation on main plot (upper-left inside axes)
    ann_x = 0.02
    ann_y = 0.95
    ax_main.text(ann_x, ann_y, ratio_text + '\n' + p_text,
                 transform=ax_main.transAxes, fontsize=12, va='top', bbox=dict(boxstyle='round', fc='white', ec='0.5', alpha=0.8))

    # Final formatting
    plt.subplots_adjust(top=0.93, left=0.08, right=0.96, bottom=0.06)
    plt.savefig(out_fname, dpi=300, facecolor='white')
    plt.close(fig)
    print(f'Saved figure to {out_fname}')


# Example usage with synthetic data if run as a script
if __name__ == '__main__':
    rng = np.random.default_rng(42)
    # Synthetic example data (replace these with your actual arrays)
    single_regular = rng.normal(loc=5.0, scale=1.0, size=10000)
    double_regular = rng.normal(loc=5.5, scale=1.1, size=10000)
    single_irregular = rng.normal(loc=4.8, scale=1.3, size=10000)
    double_irregular = rng.normal(loc=6.2, scale=1.4, size=10000)

    # Representative trial time-series (same irregular input) -- keep manageable length for plotting
    t = np.linspace(0, 20, 1000)
    driving = np.sin(2 * np.pi * 0.2 * t) + 0.5 * np.random.normal(size=t.size)
    single_rep = np.cumsum(0.1 * driving + 0.02 * rng.normal(size=t.size))
    double_rep = np.cumsum(0.14 * driving + 0.02 * rng.normal(size=t.size))

    plot_energy_comparison(single_regular, double_regular, single_irregular, double_irregular,
                           t=t, single_rep=single_rep, double_rep=double_rep)
