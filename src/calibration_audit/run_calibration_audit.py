"""Probabilistic calibration audit for GGMN AutoML forecasts (paper Section 3.5).

Aligns held-out monthly observations with the released quantile forecasts and
computes: empirical central-interval coverage (20/40/60/80%), reliability
(empirical frequency below each nominal quantile), quantile pinball losses and
their CRPS approximation, error growth and interval width by lead time, and
the observed-vs-predicted seasonal amplitude ratio.

Usage:
    python run_calibration_audit.py <predictions_quantiles.csv> <observations.csv> <out_dir>

predictions_quantiles.csv : columns item_id, timestamp, mean, 0.1 ... 0.9
                            (as produced by src/run_ggmn_pipeline.py)
observations.csv          : columns item_id, timestamp, observed
                            (as produced by parse_ggmn_ods.py)
"""
import sys, os
import numpy as np
import pandas as pd

QL = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def audit(pred_csv, obs_csv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pred = pd.read_csv(pred_csv, parse_dates=['timestamp'])
    obs = pd.read_csv(obs_csv, parse_dates=['timestamp'])
    pred['item_id'] = pred['item_id'].astype(str)
    obs['item_id'] = obs['item_id'].astype(str)
    D = pred.merge(obs, on=['item_id', 'timestamp'], how='inner')
    if D.empty:
        raise SystemExit('No overlapping (item_id, timestamp) rows.')
    t0 = pred.groupby('item_id')['timestamp'].min().rename('t0')
    D = D.merge(t0, on='item_id')
    D['lead'] = ((D['timestamp'].dt.year - D['t0'].dt.year) * 12
                 + (D['timestamp'].dt.month - D['t0'].dt.month) + 1)
    y = D['observed'].values
    for lo, hi, name in [(0.1, 0.9, 'cov80'), (0.2, 0.8, 'cov60'),
                         (0.3, 0.7, 'cov40'), (0.4, 0.6, 'cov20')]:
        D[name] = (y >= D[str(lo)]) & (y <= D[str(hi)])
    for q in QL:
        e = y - D[str(q)].values
        D[f'pinball_{q}'] = np.maximum(q * e, (q - 1) * e)
        D[f'below_{q}'] = y <= D[str(q)]
    D['crps'] = 2 * D[[f'pinball_{q}' for q in QL]].mean(axis=1)
    D['abs_err'] = np.abs(y - D['mean'])
    D['width80'] = D['0.9'] - D['0.1']

    D.to_csv(os.path.join(out_dir, 'per_step_audit.csv'), index=False)
    rel = pd.DataFrame({'tau': QL,
                        'pooled_below': [D[f'below_{q}'].mean() for q in QL]})
    rel.to_csv(os.path.join(out_dir, 'reliability.csv'), index=False)
    lead = D.groupby('lead').agg(n=('abs_err', 'size'),
                                 median_abs_err=('abs_err', 'median'),
                                 cov80=('cov80', 'mean'),
                                 median_width80=('width80', 'median'))
    lead.to_csv(os.path.join(out_dir, 'lead_time.csv'))
    amp = D.groupby('item_id').apply(
        lambda x: pd.Series({'obs_amp': x['observed'].max() - x['observed'].min(),
                             'pred_amp': x['mean'].max() - x['mean'].min()}),
        include_groups=False)
    amp['ratio'] = amp['pred_amp'] / amp['obs_amp']
    amp.to_csv(os.path.join(out_dir, 'amplitude.csv'))

    summary = {
        'wells': D['item_id'].nunique(),
        'well_months': len(D),
        'coverage_80': round(D['cov80'].mean(), 3),
        'coverage_60': round(D['cov60'].mean(), 3),
        'coverage_40': round(D['cov40'].mean(), 3),
        'coverage_20': round(D['cov20'].mean(), 3),
        'median_crps_m': round(D.groupby('item_id')['crps'].mean().median(), 3),
        'median_mae_m': round(D.groupby('item_id')['abs_err'].mean().median(), 3),
        'median_amplitude_ratio': round(amp['ratio'].median(), 3),
    }
    pd.Series(summary).to_csv(os.path.join(out_dir, 'summary.csv'))
    for k, v in summary.items():
        print(f'{k}: {v}')
    return summary


if __name__ == '__main__':
    audit(sys.argv[1], sys.argv[2], sys.argv[3])
