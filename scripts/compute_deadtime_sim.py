from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parents[1]/'model_artifacts'/'trial_results.csv'
df=pd.read_csv(p)
df.columns=[c.strip() for c in df.columns]
s=df['energy_single'].astype(float)
med=s.median()
thresh=0.1*med
stalled=(s < thresh).sum()
print(f'median_single={med:.6f}')
print(f'threshold_10pct={thresh:.6f}')
print(f'stalled_count={stalled}')
print(f'stalled_pct={stalled/len(s)*100:.4f}%')
