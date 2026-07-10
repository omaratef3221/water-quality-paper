"""Local vs country vs global modelling scope (paper Section 3.8).

Trains one consistent gradient-boosted learner (12 monthly lags + calendar
encoding) at three scopes: one model per well (local), one per country, and
one global model, with per-series normalisation, and compares 24-month test
MAE.

Usage:
    python scope_local_country_global.py <observations_multi_country.csv> <out_csv>

Input columns: country, item_id, timestamp, observed.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

LAGS, HORIZON = 12, 24


def make_xy(g):
    v = g['z'].values
    X, y, idx = [], [], []
    for i in range(LAGS, len(v)):
        X.append(np.r_[v[i - LAGS:i], g['timestamp'].dt.month.values[i]])
        y.append(v[i])
        idx.append(i)
    return np.array(X), np.array(y), idx


def recursive_forecast(model, hist, months):
    h = list(hist)
    out = []
    for m in months:
        x = np.r_[h[-LAGS:], m].reshape(1, -1)
        p = model.predict(x)[0]
        out.append(p)
        h.append(p)
    return np.array(out)


def main(obs_csv, out_csv):
    df = pd.read_csv(obs_csv, parse_dates=['timestamp'])
    df['item_id'] = df['item_id'].astype(str)
    df = df.sort_values(['item_id', 'timestamp'])
    # per-series normalisation on pre-test history
    parts = []
    for wid, g in df.groupby('item_id'):
        g = g.copy()
        tr = g.iloc[:-HORIZON]
        mu, sd = tr['observed'].mean(), tr['observed'].std() or 1.0
        g['z'] = (g['observed'] - mu) / sd
        g['mu'], g['sd'] = mu, sd
        parts.append(g)
    df = pd.concat(parts)
    rows = []
    def eval_scope(scope, fit_groups):
        for key, gg in fit_groups:
            Xs, ys = [], []
            wells = []
            for wid, g in gg.groupby('item_id'):
                tr = g.iloc[:-HORIZON]
                if len(tr) < LAGS + 12:
                    continue
                X, y, _ = make_xy(tr)
                Xs.append(X); ys.append(y); wells.append(wid)
            if not Xs:
                continue
            model = GradientBoostingRegressor(random_state=42)
            model.fit(np.vstack(Xs), np.concatenate(ys))
            for wid in wells:
                g = gg[gg['item_id'] == wid]
                tr, te = g.iloc[:-HORIZON], g.iloc[-HORIZON:]
                z = recursive_forecast(model, tr['z'].values,
                                       te['timestamp'].dt.month.values)
                pred = z * g['sd'].iloc[0] + g['mu'].iloc[0]
                rows.append({'scope': scope, 'item_id': wid,
                             'MAE': np.abs(te['observed'].values - pred).mean()})
    eval_scope('local', df.groupby('item_id'))
    eval_scope('country', df.groupby('country'))
    eval_scope('global', [('all', df)])
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)
    print(res.groupby('scope')['MAE'].agg(['median', 'mean']).round(3))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
