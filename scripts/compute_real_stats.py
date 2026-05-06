import pandas as pd
from pathlib import Path

p = Path(__file__).resolve().parents[1] / 'model_artifacts' / 'real_world_synthetic.csv'
if not p.exists():
    raise SystemExit(f'Missing {p}')

df = pd.read_csv(p)
# normalize
for c in df.columns:
    df.rename(columns={c: c.strip()}, inplace=True)
df['pendulum_type'] = df['pendulum_type'].astype(str).str.strip()
df['total_energy_J'] = pd.to_numeric(df['total_energy_J'], errors='coerce')

single = df[df.pendulum_type == 'single']
double = df[df.pendulum_type == 'double']

mean_single = single['total_energy_J'].mean()
mean_double = double['total_energy_J'].mean()

ratio = mean_double / mean_single if mean_single != 0 else float('nan')
percent_more = (mean_double - mean_single) / mean_single * 100.0 if mean_single != 0 else float('nan')

# dead-zone threshold like scripts: energy < 0.1 * median
med = single['total_energy_J'].median()
threshold = 0.1 * med
stalled = single[single['total_energy_J'] < threshold]
first_stalled = None
if not stalled.empty:
    row = stalled.iloc[0]
    first_stalled = {'trial_id': int(row['trial_id']), 'energy_J': float(row['total_energy_J'])}

# print concise
print(f'mean_single={mean_single:.4f}, mean_double={mean_double:.4f}')
print(f'ratio_double_over_single={ratio:.3f}, percent_more_double={percent_more:.1f}%')
if first_stalled:
    print(f'first_stalled_trial_id={first_stalled["trial_id"]}, energy={first_stalled["energy_J"]:.3f} J')
else:
    print('first_stalled_trial_id=None')
