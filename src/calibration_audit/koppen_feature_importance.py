"""Koppen-Geiger classification and feature-importance analysis (paper Section 3.10).

Assigns each well its Koppen-Geiger class from coordinates (kgcpy lookup of the
Beck et al. 2023 high-resolution map), stratifies forecast error by major class
and groundwater-use tier, and computes random-forest permutation importance of
per-well descriptors for log-MAE and MASE.

Usage:
    python koppen_feature_importance.py <per_well_results.csv> <out_dir>

per_well_results.csv must contain: Well ID, MAE (m), MASE, Latitude, Longitude,
count, completeness, Persistence MAE (m), SeasonalNaive MAE (m), country.
"""
import sys, os
import numpy as np
import pandas as pd
from kgcpy import lookupCZ
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_val_score

HIGH = {'IND', 'JOR', 'ESP', 'MEX', 'USA', 'THA', 'TWN'}
MODERATE = {'DEU', 'FRA', 'NLD', 'BEL', 'CZE', 'AUT', 'KOR', 'AUS', 'BRA',
            'CHL', 'PRT', 'GBR', 'CHE', 'DNK', 'ZAF'}
MAJOR = {'A': 'Tropical (A)', 'B': 'Arid (B)', 'C': 'Temperate (C)',
         'D': 'Continental (D)', 'E': 'Polar (E)'}


def main(per_well_csv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    d = pd.read_csv(per_well_csv)
    d = d[(d['MAE (m)'] <= 50) & (d['MAE (m)'] >= 1e-6) & d['MASE'].notna()
          & (d['MASE'] <= 50)].copy()
    d['koppen'] = [lookupCZ(la, lo) for la, lo in zip(d['Latitude'], d['Longitude'])]
    d['koppen_major'] = d['koppen'].str[0].map(MAJOR)
    d['gw_use'] = d['country'].map(lambda c: 2 if c in HIGH else (1 if c in MODERATE else 0))
    d['seas_strength'] = (d['Persistence MAE (m)'] / d['SeasonalNaive MAE (m)']
                          ).replace([np.inf, -np.inf], np.nan)
    d['abs_lat'] = d['Latitude'].abs()
    d.to_csv(os.path.join(out_dir, 'wells_koppen.csv'), index=False)
    print(d.groupby('koppen_major')['MAE (m)'].median().round(2))

    feats = ['count', 'completeness', 'abs_lat', 'seas_strength', 'gw_use']
    X = pd.concat([d[feats], pd.get_dummies(d['koppen_major'], prefix='kz')], axis=1)
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    for target, name in [(np.log10(d['MAE (m)'].clip(1e-3)), 'logMAE'),
                         (d['MASE'].clip(0, 10), 'MASE')]:
        rf = RandomForestRegressor(n_estimators=400, random_state=42, min_samples_leaf=5)
        cv = cross_val_score(rf, X, target, cv=KFold(5, shuffle=True, random_state=42),
                             scoring='r2')
        rf.fit(X, target)
        pi = permutation_importance(rf, X, target, n_repeats=20, random_state=42)
        imp = pd.Series(pi.importances_mean, index=X.columns)
        kz = imp[[c for c in X.columns if c.startswith('kz_')]].sum()
        imp2 = imp[feats].copy()
        imp2['koppen_zone'] = kz
        imp2 = (imp2 / imp2.sum() * 100).round(1).sort_values(ascending=False)
        imp2.to_csv(os.path.join(out_dir, f'importance_{name}.csv'))
        print(f'{name}: cv R2 = {cv.mean():.2f}')
        print(imp2)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
