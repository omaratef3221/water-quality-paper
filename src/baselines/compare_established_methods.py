"""Benchmark against established groundwater forecasters (paper Section 3.7).

Fits, per well: ARIMA (AIC-selected, non-seasonal), seasonal ARIMA (12-month
cycle), Holt-Winters exponential smoothing, Theta, Prophet, an LSTM and a
CNN-LSTM, on the pre-test history only, forecasts the same 24-month window as
the AutoML ensemble and scores all methods on the identical held-out
observations. A median-absolute-deviation filter removes gross sentinel
artefacts (e.g. -777) before fitting.

Usage:
    python compare_established_methods.py <observations.csv> <predictions_quantiles.csv> <out_csv>

Requires: statsmodels, prophet (optional), torch (optional). Methods whose
dependency is missing are skipped with a warning.
"""
import sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HORIZON = 24


def mad_filter(v, k=8.0):
    med = np.median(v)
    mad = np.median(np.abs(v - med)) or 1e-9
    return v[np.abs(v - med) < k * 1.4826 * mad]


def fit_arima(y, seasonal=False):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    best, best_aic = None, np.inf
    orders = [(p, d, q) for p in (0, 1, 2) for d in (0, 1) for q in (0, 1, 2)]
    for o in orders:
        try:
            m = SARIMAX(y, order=o,
                        seasonal_order=(1, 0, 1, 12) if seasonal else (0, 0, 0, 0),
                        enforce_stationarity=False, enforce_invertibility=False
                        ).fit(disp=False)
            if m.aic < best_aic:
                best, best_aic = m, m.aic
        except Exception:
            continue
    return None if best is None else best.forecast(HORIZON)


def fit_holtwinters(y):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    m = ExponentialSmoothing(y, trend='add',
                             seasonal='add' if len(y) >= 36 else None,
                             seasonal_periods=12).fit()
    return m.forecast(HORIZON)


def fit_theta(y):
    from statsmodels.tsa.forecasting.theta import ThetaModel
    return ThetaModel(pd.Series(y), period=12).fit().forecast(HORIZON).values


def fit_prophet(y, dates):
    from prophet import Prophet
    df = pd.DataFrame({'ds': dates, 'y': y})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                daily_seasonality=False)
    m.fit(df)
    fut = m.make_future_dataframe(periods=HORIZON, freq='MS')
    return m.predict(fut)['yhat'].values[-HORIZON:]


def _torch_forecast(y, conv=False, lookback=24, epochs=200):
    import torch
    import torch.nn as nn
    y = np.asarray(y, dtype=np.float32)
    mu, sd = y.mean(), y.std() or 1.0
    z = (y - mu) / sd
    X = np.stack([z[i:i + lookback] for i in range(len(z) - lookback)])
    T = z[lookback:]
    X = torch.tensor(X).unsqueeze(-1)
    T = torch.tensor(T)
    layers = []
    if conv:
        net_conv = nn.Conv1d(1, 8, 3, padding=1)
    lstm = nn.LSTM(8 if conv else 1, 32, batch_first=True)
    head = nn.Linear(32, 1)
    params = list(lstm.parameters()) + list(head.parameters()) + (list(net_conv.parameters()) if conv else [])
    opt = torch.optim.Adam(params, lr=1e-2)
    lossf = nn.MSELoss()
    for _ in range(epochs):
        opt.zero_grad()
        inp = X
        if conv:
            inp = net_conv(X.transpose(1, 2)).transpose(1, 2)
        out, _ = lstm(inp)
        pred = head(out[:, -1, :]).squeeze(-1)
        loss = lossf(pred, T)
        loss.backward()
        opt.step()
    hist = list(z[-lookback:])
    preds = []
    with torch.no_grad():
        for _ in range(HORIZON):
            x = torch.tensor(np.array(hist[-lookback:], dtype=np.float32)).reshape(1, lookback, 1)
            if conv:
                x = net_conv(x.transpose(1, 2)).transpose(1, 2)
            out, _ = lstm(x)
            p = head(out[:, -1, :]).item()
            preds.append(p)
            hist.append(p)
    return np.array(preds) * sd + mu


def main(obs_csv, pred_csv, out_csv):
    obs = pd.read_csv(obs_csv, parse_dates=['timestamp'])
    pred = pd.read_csv(pred_csv, parse_dates=['timestamp'])
    obs['item_id'] = obs['item_id'].astype(str)
    pred['item_id'] = pred['item_id'].astype(str)
    rows = []
    for wid, p in pred.groupby('item_id'):
        o = obs[obs['item_id'] == wid].sort_values('timestamp')
        test = o.merge(p[['timestamp', 'mean']], on='timestamp')
        train = o[o['timestamp'] < p['timestamp'].min()]
        y = mad_filter(train['observed'].values)
        if len(y) < 48 or len(test) == 0:
            continue
        fc = {'WeightedEnsemble': test['mean'].values}
        try:
            fc['ARIMA'] = fit_arima(y)
            fc['SARIMA'] = fit_arima(y, seasonal=True)
            fc['HoltWinters'] = fit_holtwinters(y)
            fc['Theta'] = fit_theta(y)
        except ImportError:
            print('statsmodels missing: classical methods skipped')
        try:
            fc['Prophet'] = fit_prophet(y, train['timestamp'].values[-len(y):])
        except ImportError:
            pass
        try:
            fc['LSTM'] = _torch_forecast(y)
            fc['CNN-LSTM'] = _torch_forecast(y, conv=True)
        except ImportError:
            pass
        n = len(test)
        for name, f in fc.items():
            if f is None:
                continue
            f = np.asarray(f)[:n]
            rows.append({'item_id': wid, 'method': name,
                         'MAE': np.abs(test['observed'].values - f).mean()})
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)
    print(res.groupby('method')['MAE'].median().round(3).sort_values())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
