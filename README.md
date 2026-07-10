# A multi-country benchmark of AutoML-based monthly groundwater level forecasting (GGMN)

Code accompanying the manuscript:

> Elgendy, O., Barneih, F., Torfa, W., Giwa, A., Ademola, H., & Al Shehhi, M. R.
> *A multi-country benchmark of AutoML-based monthly groundwater level
> forecasting using the Global Groundwater Monitoring Network (GGMN).*
> Submitted to Computers & Geosciences (2026).

The pipeline harmonises raw GGMN archives from 32 countries, fits an
AutoGluon-TimeSeries model portfolio (classical, machine-learning and
deep-learning learners combined in a weighted ensemble) per country, forecasts
groundwater heads 24 months ahead with 10-90% predictive intervals, and audits
the probabilistic calibration of those intervals against held-out observations.

## Purpose of each component

| Path | Purpose (paper section) |
|---|---|
| `src/run_ggmn_pipeline.py` | End-to-end per-country pipeline: parse GGMN OpenDocument archives, monthly aggregation, well selection, AutoGluon-TimeSeries fit, 24-month quantile forecasts, per-well evaluation and figures (Sections 2-3.6) |
| `src/calibration_audit/parse_ggmn_ods.py` | Fast standalone parser: GGMN `.ods` monitoring files -> monthly mean series |
| `src/calibration_audit/run_calibration_audit.py` | Probabilistic calibration audit: interval coverage, reliability, pinball/CRPS, lead-time error growth, amplitude ratio (Section 3.5, Figure 9) |
| `src/calibration_audit/koppen_feature_importance.py` | Koppen-Geiger classification of wells and random-forest permutation importance of skill controls (Section 3.10, Table 10) |
| `src/baselines/compare_established_methods.py` | ARIMA / SARIMA / Holt-Winters / Theta / Prophet / LSTM / CNN-LSTM comparison on the same test windows (Section 3.7, Table 7) |
| `src/baselines/scope_local_country_global.py` | Local vs country vs global modelling-scope experiment (Section 3.8, Table 8) |
| `example/` | Sample data (3 Finnish GGMN wells) and a quick test |

## Installation

Python >= 3.10.

```bash
pip install -r requirements.txt
```

The quick test below needs only `numpy` and `pandas`. The full pipeline
additionally needs `autogluon.timeseries` and `odfpy`; the optional neural /
Prophet baselines need `torch` and `prophet`.

## Quick test (run this first)

From the repository root:

```bash
python example/quick_test.py
```

This runs the calibration audit on the included sample (3 wells, 65 held-out
well-months) and finishes with `QUICK TEST PASSED` in a few seconds. Outputs
(per-step audit table, reliability and lead-time curves, summary) are written
to `example/quick_test_output/`.

## Reproducing the paper

1. **Data.** Download the per-country archives (`<ISO3> - GGMN.zip`) from the
   GGMN portal, https://ggmn.un-igrac.org (openly licensed, predominantly
   CC BY 4.0; DOI 10.58154/6Z0Y-DA34), into a working directory.
2. **Pipeline.** Run `python src/run_ggmn_pipeline.py` in that directory. Each
   country produces `wells_summary.csv`, `leaderboard.csv`,
   `predictions_quantiles.csv`, `evaluation_results.csv` and figures.
3. **Calibration audit.** Convert the raw monitoring files of the audited
   countries with `parse_ggmn_ods.py`, then run `run_calibration_audit.py`
   on each country's predictions/observations pair.
4. **Skill controls.** Run `koppen_feature_importance.py` on the consolidated
   per-well results table.
5. **Baseline comparisons.** Run the two scripts in `src/baselines/`.

## Data availability

Groundwater level data are redistributed by IGRAC's Global Groundwater
Monitoring Network and are not copied into this repository; download them from
https://ggmn.un-igrac.org. The sample files in `example/` are a minimal
derived extract (3 wells) included solely to make the quick test self-contained.

## License

MIT (see `LICENSE`).
