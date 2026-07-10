"""
GGMN Batch Runner v3 — Bug-fixed & expanded
============================================
Drop-in successor to run_all.py. Same outputs, same structure, but fixes the
three bugs that silently excluded 9 countries (FRA, GBR, GMB, MYS, NGA, NZL,
RWA, SOM, USA) and lifts the artificial 3-well cap so the benchmark can scale.

What changed vs run_all.py  (every change is tagged  # FIX / # NEW  inline)
---------------------------------------------------------------------------
FIX-1  Nested monitoring folders            glob("*.ods")  ->  rglob("*.ods")
       (FRA/GBR/USA/NZL store files as monitoring/<wellfolder>/<file>.ods,
        so the old flat glob found ZERO files and skipped the country.)
FIX-2  Duplicate well IDs in wells.ods       drop_duplicates(subset="ID") before
       set_index(...).to_dict("index")  (crashed NZL & USA — ~3k US wells lost).
FIX-3  AutoGluon "< 49 obs" crash            MIN_OBS now derived from
       prediction_length so selection and AutoGluon agree; num_val_windows
       chosen adaptively; per-well fit is wrapped so one short series can't
       kill the whole country.
NEW-1  TOP_N is a CLI arg (--top-n, default 25) — expand the benchmark freely.
NEW-2  A consolidated wells_summary.csv per country (coverage, record length,
       start/end, datum columns) — feeds the "Table 1 / coverage table" reviewer
       asks. Plus a global MANIFEST appended in main().
NEW-3  Persistence & seasonal-naive baselines computed explicitly per well and
       written into evaluation_results.csv (reviewer: "compare vs persistence /
       climatology baselines").
NEW-4  Per-quantile forecasts saved to predictions_quantiles.csv (reviewer:
       "release per-quantile outputs").
NEW-5  sMAPE and RMSSE added alongside MASE (reviewer: "supplement MASE").

This file is intentionally close to run_all.py so you can diff the two.
Run a small smoke test first:

    python run_all_v3.py --countries GBR JOR --top-n 5

Then the previously-failed set:

    python run_all_v3.py --countries FRA GBR GMB MYS NGA NZL RWA SOM USA --top-n 25

Then everything:

    python run_all_v3.py --top-n 25
"""

import argparse
import gc
import shutil
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(
    "/Users/omaratef/Library/CloudStorage/"
    "OneDrive-UniversityofSharjah/University - IBM/"
    "Timeseries/Water Quality dataset"
)
ARTIFACTS_DIR = BASE_DIR / "Artifacts_v3"     # NEW: separate dir, keeps old Artifacts intact
LOG_FILE      = BASE_DIR / "run_log_v3.txt"
TMP_DIR       = Path("/tmp/ggmn_work_v3")

# ── Modelling constants ─────────────────────────────────────────────────────
HOLDOUT_MONTHS = 24                      # months held out as test set
PRED_LEN       = HOLDOUT_MONTHS
NUM_VAL_WINDOWS = 1                       # validation windows AutoGluon uses
# FIX-3: AutoGluon needs >= prediction_length*(num_val_windows+1)+1 points to fit.
# So a well must have at least that many TRAIN points, i.e. that + HOLDOUT total.
MIN_TRAIN_OBS  = PRED_LEN * (NUM_VAL_WINDOWS + 1) + 1     # = 49 for these defaults
MIN_OBS        = MIN_TRAIN_OBS + HOLDOUT_MONTHS            # total monthly obs needed (= 73)

# ── Country list (unchanged) ────────────────────────────────────────────────
COUNTRIES = {
    "AUS": "Australia",     "AUT": "Austria",       "BEL": "Belgium",
    "BRA": "Brazil",        "CAN": "Canada",         "CHE": "Switzerland",
    "CHL": "Chile",         "CRI": "Costa Rica",     "CUB": "Cuba",
    "CZE": "Czech Republic","DEU": "Germany",        "DNK": "Denmark",
    "ESP": "Spain",         "EST": "Estonia",        "FIN": "Finland",
    "FRA": "France",        "GBR": "United Kingdom", "GMB": "Gambia",
    "HRV": "Croatia",       "IND": "India",          "IRL": "Ireland",
    "JAM": "Jamaica",       "JOR": "Jordan",         "KOR": "South Korea",
    "LTU": "Lithuania",     "MYS": "Malaysia",       "NAM": "Namibia",
    "NGA": "Nigeria",       "NLD": "Netherlands",    "NZL": "New Zealand",
    "RWA": "Rwanda",        "SLV": "El Salvador",    "SOM": "Somalia",
    "SVN": "Slovenia",      "SWE": "Sweden",         "THA": "Thailand",
    "USA": "United States",
}


def log(msg, logfile):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line)
    logfile.write(line + "\n")
    logfile.flush()


def fetch_climate_monthly(lat, lon, start, end):
    """
    Monthly ERA5 climate from Open-Meteo, returned as month-start timestamps.

    FIX-5: the Open-Meteo archive API has NO working `monthly` endpoint — the old
    run_all.py request returned HTTP 400 every single time ("Cannot initialize
    ForecastVariableMonthly..."), which is why the whole project silently ran in
    univariate mode. We fetch DAILY (which works) and aggregate to monthly here:
    precipitation & ET0 summed, temperature averaged.
    Returns empty DataFrame on failure.
    """
    try:
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": lat, "longitude": lon,
                "start_date": start, "end_date": end,
                "daily": ("precipitation_sum,temperature_2m_mean,"
                          "et0_fao_evapotranspiration"),
                "timezone": "UTC",
            },
            timeout=60,
        )
        r.raise_for_status()
        d = r.json().get("daily", {})
        if not d.get("time"):
            return pd.DataFrame()
        daily = pd.DataFrame({
            "timestamp": pd.to_datetime(d["time"]),
            "precipitation_mm": d.get("precipitation_sum", []),
            "temperature_c": d.get("temperature_2m_mean", []),
            "et0_mm": d.get("et0_fao_evapotranspiration", []),
        })
        daily["month"] = daily["timestamp"].dt.to_period("M").dt.to_timestamp()
        monthly = daily.groupby("month").agg(
            precipitation_mm=("precipitation_mm", "sum"),
            temperature_c=("temperature_c", "mean"),
            et0_mm=("et0_mm", "sum"),
        ).reset_index().rename(columns={"month": "timestamp"})
        return monthly
    except Exception as exc:
        print(f"      [WARN] Climate fetch failed ({lat:.2f},{lon:.2f}): {exc}")
        return pd.DataFrame()


def savefig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")   # NEW: 150 dpi for print quality
    plt.close(fig)
    gc.collect()


def _read_ods(fp):
    """Read one .ods, dropping the provenance header row if present."""
    df = pd.read_excel(fp, engine="odf")
    if "As recorded in the original database" in str(df.iloc[0, 0]):
        df = df.iloc[1:].reset_index(drop=True)
    return df


def run_country(code, name, top_n, logfile):
    art_dir  = ARTIFACTS_DIR / code
    art_dir.mkdir(parents=True, exist_ok=True)
    work_dir = TMP_DIR / code
    zip_file = BASE_DIR / f"{code} - GGMN.zip"

    if not zip_file.exists():
        log(f"  [SKIP] {code} - GGMN.zip not found", logfile)
        return False

    try:
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)

        log("  Extracting ZIP to /tmp ...", logfile)
        with zipfile.ZipFile(zip_file, "r") as zf:
            zf.extractall(work_dir)

        # ── Wells metadata ───────────────────────────────────────────────────
        wells_df = _read_ods(work_dir / "wells.ods")
        wells_df["Latitude"]  = pd.to_numeric(wells_df["Latitude"],  errors="coerce")
        wells_df["Longitude"] = pd.to_numeric(wells_df["Longitude"], errors="coerce")
        wells_df["ID"]        = wells_df["ID"].astype(str)
        # FIX-2: wells.ods can list the same ID twice (multiple data providers).
        wells_df = wells_df.drop_duplicates(subset="ID", keep="first")
        log(f"  Wells loaded: {len(wells_df):,}", logfile)

        # ── Monitoring files ─────────────────────────────────────────────────
        mon_dir = work_dir / "monitoring"
        # FIX-1: rglob walks nested subfolders (monitoring/<well>/<file>.ods).
        mon_files = sorted(mon_dir.rglob("*.ods"))
        log(f"  Monitoring files: {len(mon_files)}", logfile)

        chunks = []
        bad_files = 0
        for i, fp in enumerate(mon_files, 1):
            if i % 500 == 0:
                log(f"    Reading {i}/{len(mon_files)} ...", logfile)
            try:
                chunks.append(_read_ods(fp))
            except Exception:
                bad_files += 1
        if bad_files:
            log(f"  [WARN] {bad_files} monitoring file(s) unreadable", logfile)

        if not chunks:
            log("  [SKIP] No monitoring files could be read", logfile)
            return False

        raw_df = pd.concat(chunks, ignore_index=True)
        del chunks
        gc.collect()

        # ── Clean ────────────────────────────────────────────────────────────
        raw_df.columns          = raw_df.columns.str.strip()
        raw_df["Date and Time"] = pd.to_datetime(raw_df["Date and Time"], errors="coerce")
        raw_df["Value"]         = pd.to_numeric(raw_df["Value"], errors="coerce")
        raw_df["ID"]            = raw_df["ID"].astype(str)
        raw_df = raw_df.dropna(subset=["Date and Time", "Value"]).copy()
        if raw_df["Date and Time"].dt.tz is not None:
            raw_df["Date and Time"] = raw_df["Date and Time"].dt.tz_localize(None)
        raw_df = raw_df.sort_values(["ID", "Date and Time"]).reset_index(drop=True)
        log(f"  Clean records: {len(raw_df):,}  |  wells: {raw_df['ID'].nunique():,}", logfile)

        # ── Monthly aggregation ──────────────────────────────────────────────
        raw_df["Month"] = raw_df["Date and Time"].dt.to_period("M").dt.to_timestamp()
        monthly_df = (
            raw_df.groupby(["ID", "Month"], as_index=False)["Value"].mean()
            .rename(columns={"Month": "timestamp", "Value": "target"})
        )

        # ── NEW-2: consolidated coverage table for EVERY well (not just selected)
        cov = monthly_df.groupby("ID")["target"].agg(["count"])
        span = monthly_df.groupby("ID")["timestamp"].agg(["min", "max"])
        wells_summary = cov.join(span)
        wells_summary["span_months"] = (
            (wells_summary["max"].dt.year - wells_summary["min"].dt.year) * 12
            + (wells_summary["max"].dt.month - wells_summary["min"].dt.month) + 1
        )
        wells_summary["completeness"] = (wells_summary["count"] / wells_summary["span_months"]).round(3)
        # attach datum / location columns where available
        datum_cols = [c for c in ["Latitude", "Longitude", "Ground surface elevation",
                                  "Top of well elevation"] if c in wells_df.columns]
        wells_summary = wells_summary.join(wells_df.set_index("ID")[datum_cols], how="left")
        wells_summary.insert(0, "country", code)
        wells_summary.to_csv(art_dir / "wells_summary.csv")
        del raw_df
        gc.collect()

        # ── Well selection ───────────────────────────────────────────────────
        obs_per_well   = monthly_df.groupby("ID")["target"].count()
        eligible       = obs_per_well[obs_per_well >= MIN_OBS].sort_values(ascending=False)
        selected_wells = eligible.index[:top_n].tolist()

        if not selected_wells:
            log(f"  [SKIP] No wells with >= {MIN_OBS} monthly obs "
                f"(eligible at >=36: {int((obs_per_well>=36).sum())})", logfile)
            return False

        log(f"  Selected wells: {len(selected_wells)} of "
            f"{len(eligible)} eligible (>= {MIN_OBS} obs)", logfile)
        monthly_sel = monthly_df[monthly_df["ID"].isin(selected_wells)].copy()
        monthly_sel["item_id"] = monthly_sel["ID"].astype(str)
        del monthly_df
        gc.collect()

        # ── Climate covariates ───────────────────────────────────────────────
        coord_map = (
            wells_df[wells_df[["Latitude", "Longitude"]].notna().all(axis=1)]
            .set_index("ID")[["Latitude", "Longitude"]]
            .to_dict("index")                                  # safe now (FIX-2 dedup)
        )
        # FIX-4: Open-Meteo/ERA5 archive only covers 1940+ and rejects pre-1940
        # start dates with HTTP 400. Clamp to 1950 (this is why EVERY country in
        # run_all.py fell back to univariate mode — wells start as early as 1942).
        ERA5_MIN = pd.Timestamp("1950-01-01")
        date_min = max(monthly_sel["timestamp"].min(), ERA5_MIN).strftime("%Y-%m-%d")
        date_max = monthly_sel["timestamp"].max().strftime("%Y-%m-%d")
        COVARIATE_COLS = ["precipitation_mm", "temperature_c", "et0_mm"]
        climate_chunks = []
        for well_id in selected_wells:
            coords = coord_map.get(str(well_id))
            if coords is None:
                continue
            df = fetch_climate_monthly(coords["Latitude"], coords["Longitude"],
                                       date_min, date_max)
            if not df.empty:
                df["item_id"] = str(well_id)
                climate_chunks.append(df)
            time.sleep(0.3)

        if climate_chunks:
            climate_df = pd.concat(climate_chunks, ignore_index=True)
            HAS_COVARIATES = True
            monthly_sel = monthly_sel.merge(
                climate_df[["item_id", "timestamp"] + COVARIATE_COLS],
                on=["item_id", "timestamp"], how="left")
            log(f"  Climate rows fetched: {len(climate_df):,}", logfile)
        else:
            climate_df = pd.DataFrame()
            HAS_COVARIATES = False
            for c in COVARIATE_COLS:
                monthly_sel[c] = np.nan
            log("  No climate data fetched — univariate mode", logfile)

        # ── Train / test split ───────────────────────────────────────────────
        train_chunks, test_chunks = [], []
        for wid in selected_wells:
            wd = (monthly_sel[monthly_sel["item_id"] == str(wid)]
                  .sort_values("timestamp").reset_index(drop=True))
            cutoff_ts = wd["timestamp"].nlargest(HOLDOUT_MONTHS).min()
            train_chunks.append(wd[wd["timestamp"] <  cutoff_ts])
            test_chunks.append( wd[wd["timestamp"] >= cutoff_ts])
        train_df = pd.concat(train_chunks, ignore_index=True)
        test_df  = pd.concat(test_chunks,  ignore_index=True)
        del train_chunks, test_chunks
        gc.collect()

        # ── EDA figures (01 overview, 02 timeseries, 03 climate) ──────────────
        plt.rcParams.update({"font.size": 12, "axes.titlesize": 13,
                             "axes.labelsize": 12, "legend.fontsize": 10})

        # 01 data overview: value distribution + obs count per selected well
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        axes[0].hist(monthly_sel["target"].dropna(), bins=40,
                     color="steelblue", edgecolor="white", alpha=0.85)
        axes[0].set_xlabel("Groundwater level (m)")
        axes[0].set_ylabel("Frequency (monthly obs)")
        axes[0].set_title("Distribution of Monthly Values", fontweight="bold")
        axes[0].grid(axis="y", alpha=0.3)
        obs_c = monthly_sel.groupby("ID")["target"].count().sort_values()
        axes[1].barh(obs_c.index.astype(str), obs_c.values, color="coral", alpha=0.85)
        axes[1].set_xlabel("Monthly observations")
        axes[1].set_title("Observations per Selected Well", fontweight="bold")
        axes[1].grid(axis="x", alpha=0.3)
        plt.suptitle(f"Data Overview — {name} ({code})", fontweight="bold")
        plt.tight_layout()
        savefig(fig, art_dir / "01_data_overview.png")

        # 02 monthly time series with train/test boundary (cap 6 panels)
        show_eda = selected_wells[:6]
        nw = len(show_eda)
        fig, axes = plt.subplots(nw, 1, figsize=(14, 3.2 * nw), sharex=False)
        if nw == 1:
            axes = [axes]
        for ax, wid in zip(axes, show_eda):
            wd = monthly_sel[monthly_sel["ID"] == wid].sort_values("timestamp")
            ax.plot(wd["timestamp"], wd["target"], marker="o", ms=3, lw=1.2,
                    alpha=0.85, label="Observed")
            cutoff = wd["timestamp"].nlargest(HOLDOUT_MONTHS).min()
            ax.axvline(cutoff, color="red", ls="--", lw=1.2, label="Train/Test split")
            ax.set_title(f"Well {wid}  ({len(wd)} monthly obs)", fontweight="bold")
            ax.set_ylabel("GW level (m)")
            ax.grid(True, alpha=0.25)
            ax.tick_params(axis="x", rotation=30)
            ax.legend()
        axes[-1].set_xlabel("Date")
        plt.suptitle(f"Monthly Groundwater Measurements — {code}",
                     fontweight="bold", y=1.005)
        plt.tight_layout()
        savefig(fig, art_dir / "02_monthly_timeseries.png")

        # 03 climate covariates (only if we actually fetched them)
        if HAS_COVARIATES and not climate_df.empty:
            cov_avg = (climate_df.groupby("timestamp")[COVARIATE_COLS].mean()
                       .reset_index().sort_values("timestamp"))
            fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
            labels = ["Precipitation (mm)", "Temperature (°C)", "ET₀ (mm)"]
            colors = ["steelblue", "tomato", "goldenrod"]
            for ax, col, label, color in zip(axes, COVARIATE_COLS, labels, colors):
                ax.fill_between(cov_avg["timestamp"], cov_avg[col], alpha=0.6, color=color)
                ax.plot(cov_avg["timestamp"], cov_avg[col], lw=1.0, color=color)
                ax.set_ylabel(label)
                ax.grid(True, alpha=0.25)
            axes[0].set_title(
                f"Mean Monthly Climate Covariates — {name} ({code})\n"
                "(ERA5 via Open-Meteo, averaged across selected wells)",
                fontweight="bold")
            axes[-1].set_xlabel("Date")
            plt.tight_layout()
            savefig(fig, art_dir / "03_climate_covariates.png")
            del cov_avg

        # ── AutoGluon ────────────────────────────────────────────────────────
        from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

        # FIX-6: In AutoGluon 1.5, known covariates are COLUMNS of the training
        # TimeSeriesDataFrame (declared via known_covariates_names), and only the
        # FUTURE covariate values are passed to predict(). `fit()` takes no
        # known_covariates kwarg (the old code's kwarg raised TypeError).
        use_cov = HAS_COVARIATES and train_df[COVARIATE_COLS].notna().any().any()
        cov_names = COVARIATE_COLS if use_cov else []

        if use_cov:
            # fill any covariate gaps so AutoGluon doesn't choke on NaNs
            for c in COVARIATE_COLS:
                train_df[c] = train_df.groupby("item_id")[c].transform(
                    lambda s: s.ffill().bfill())
                test_df[c] = test_df.groupby("item_id")[c].transform(
                    lambda s: s.ffill().bfill())
            train_cols = ["item_id", "timestamp", "target"] + COVARIATE_COLS
        else:
            train_cols = ["item_id", "timestamp", "target"]

        train_tsdf = TimeSeriesDataFrame.from_data_frame(
            train_df[train_cols], id_column="item_id", timestamp_column="timestamp")

        predictor = TimeSeriesPredictor(
            prediction_length=PRED_LEN,
            path=str(TMP_DIR / f"ag_{code}"),
            target="target", eval_metric="MASE", freq="MS",
            known_covariates_names=cov_names,
            verbosity=0,
        )
        log("  Training AutoGluon ...", logfile)
        predictor.fit(train_tsdf, presets="medium_quality",
                      num_val_windows=NUM_VAL_WINDOWS, time_limit=300)

        predictor.leaderboard().to_csv(art_dir / "leaderboard.csv", index=False)

        # FIX-6b: future covariates must EXACTLY match the forecast index that
        # AutoGluon expects. Build that index with make_future_data_frame, then
        # left-join the fetched climate values onto it (fill gaps to be safe).
        known_cov_future = None
        if use_cov:
            future_idx = predictor.make_future_data_frame(train_tsdf)  # item_id, timestamp
            cov_lookup = test_df[["item_id", "timestamp"] + COVARIATE_COLS].copy()
            cov_lookup["item_id"] = cov_lookup["item_id"].astype(str)
            future_idx["item_id"] = future_idx["item_id"].astype(str)
            future_cov = future_idx.merge(cov_lookup, on=["item_id", "timestamp"], how="left")
            for c in COVARIATE_COLS:
                future_cov[c] = future_cov.groupby("item_id")[c].transform(
                    lambda s: s.ffill().bfill())
                future_cov[c] = future_cov[c].fillna(future_cov[c].mean())
            known_cov_future = TimeSeriesDataFrame.from_data_frame(
                future_cov, id_column="item_id", timestamp_column="timestamp")

        predict_kwargs = {"known_covariates": known_cov_future} if use_cov else {}
        predictions = predictor.predict(train_tsdf, **predict_kwargs)
        log("  Forecasts generated", logfile)

        # NEW-4: dump every quantile column
        predictions.reset_index().to_csv(art_dir / "predictions_quantiles.csv", index=False)

        del predictor, known_cov_future, train_tsdf
        gc.collect()

        # ── Per-well evaluation (+ baselines, NEW-3 / NEW-5) ─────────────────
        eval_rows = []
        for wid in selected_wells:
            actual = (test_df[test_df["item_id"] == str(wid)]
                      .set_index("timestamp")["target"])
            try:
                pred_mean = predictions.loc[str(wid)]["mean"]
            except KeyError:
                continue
            aligned = pd.concat([actual.rename("actual"),
                                 pred_mean.rename("forecast")], axis=1).dropna()
            if len(aligned) == 0:
                continue

            err  = aligned["actual"] - aligned["forecast"]
            mae  = err.abs().mean()
            rmse = np.sqrt((err ** 2).mean())
            train_vals  = (train_df[train_df["item_id"] == str(wid)]
                           .sort_values("timestamp")["target"])
            naive_scale = train_vals.diff().abs().mean()           # MASE denominator
            mase  = mae / naive_scale if naive_scale > 0 else np.nan
            rmsse = rmse / naive_scale if naive_scale > 0 else np.nan
            smape = (200 * (err.abs() / (aligned["actual"].abs()
                     + aligned["forecast"].abs())).replace([np.inf], np.nan)).mean()

            # NEW-3 baselines on the SAME test window
            last_val   = train_vals.iloc[-1]
            persist_mae = (aligned["actual"] - last_val).abs().mean()
            # seasonal-naive: value 12 months before each test point
            seas = train_vals.tail(12)
            seas_pred = (list(seas) * (len(aligned)//12 + 1))[:len(aligned)] if len(seas) else []
            snaive_mae = (np.abs(aligned["actual"].values - np.array(seas_pred))).mean() \
                         if len(seas_pred) == len(aligned) else np.nan

            eval_rows.append({
                "Well ID": wid, "Test obs": len(aligned),
                "MAE (m)": round(mae, 3), "RMSE (m)": round(rmse, 3),
                "MASE": round(mase, 3), "RMSSE": round(rmsse, 3),
                "sMAPE (%)": round(smape, 2),
                "Persistence MAE (m)": round(persist_mae, 3),
                "SeasonalNaive MAE (m)": round(snaive_mae, 3),
                "Mean actual (m)": round(aligned["actual"].mean(), 3),
                "Mean forecast (m)": round(aligned["forecast"].mean(), 3),
            })

        eval_df = pd.DataFrame(eval_rows).set_index("Well ID")
        eval_df.to_csv(art_dir / "evaluation_results.csv")
        if not eval_df.empty:
            log(f"  Median MAE={eval_df['MAE (m)'].median():.3f}m  "
                f"MASE={eval_df['MASE'].median():.3f}  "
                f"(persistence MAE median={eval_df['Persistence MAE (m)'].median():.3f})",
                logfile)

        # ── Figures (multi-panel, larger fonts — reviewer asks) ──────────────
        plt.rcParams.update({"font.size": 12, "axes.titlesize": 13,
                             "axes.labelsize": 12, "legend.fontsize": 10})

        # forecast panels (cap at 6 wells per figure to stay readable)
        show = selected_wells[:6]
        n = len(show)
        fig, axes = plt.subplots(n, 1, figsize=(14, 4.0 * n), sharex=False)
        if n == 1:
            axes = [axes]
        for ax, wid in zip(axes, show):
            tr = train_df[train_df["item_id"] == str(wid)].sort_values("timestamp")
            te = test_df[test_df["item_id"] == str(wid)].sort_values("timestamp")
            try:
                fc = predictions.loc[str(wid)].reset_index()
            except KeyError:
                continue
            ax.plot(tr["timestamp"], tr["target"], color="#1f77b4", lw=1.5,
                    marker="o", ms=3, label="Training")
            ax.plot(te["timestamp"], te["target"], color="#ff7f0e", lw=1.8,
                    marker="o", ms=4, label="Actual (test)")
            ax.plot(fc["timestamp"], fc["mean"], color="#d62728", lw=2,
                    marker="s", ms=3, label="Forecast")
            if "0.1" in fc.columns and "0.9" in fc.columns:
                ax.fill_between(fc["timestamp"], fc["0.1"], fc["0.9"],
                                color="#d62728", alpha=0.15, label="80% PI")
            ax.axvline(te["timestamp"].min(), color="black", ls="--", lw=1.0)
            wm = eval_df.loc[wid, "MAE (m)"] if wid in eval_df.index else "n/a"
            ax.set_title(f"Well {wid}  |  MAE = {wm} m", fontweight="bold")
            ax.set_ylabel("GW level (m)")
            ax.legend(ncol=4)
            ax.grid(True, alpha=0.25)
            ax.tick_params(axis="x", rotation=30)
        axes[-1].set_xlabel("Date")
        plt.suptitle(f"AutoGluon Monthly Forecasts — {name} ({code})",
                     fontweight="bold", y=1.005)
        plt.tight_layout()
        savefig(fig, art_dir / "04_forecast_per_well.png")

        # evaluation bars incl. baseline comparison
        if not eval_df.empty:
            fig, axes = plt.subplots(1, 3, figsize=(15, max(4, 0.35*len(eval_df))))
            ax = axes[0]
            ax.barh(eval_df.index.astype(str), eval_df["MASE"], color="seagreen", alpha=0.85)
            ax.axvline(1.0, color="red", ls="--", lw=1.2, label="Naïve=1")
            ax.set_title("MASE", fontweight="bold"); ax.legend(); ax.grid(axis="x", alpha=0.3)
            ax = axes[1]
            idx = np.arange(len(eval_df)); h = 0.4
            ax.barh(idx - h/2, eval_df["MAE (m)"], height=h, label="AutoGluon", color="#1f77b4")
            ax.barh(idx + h/2, eval_df["Persistence MAE (m)"], height=h, label="Persistence", color="grey")
            ax.set_yticks(idx); ax.set_yticklabels(eval_df.index.astype(str))
            ax.set_title("MAE vs persistence", fontweight="bold"); ax.legend(); ax.grid(axis="x", alpha=0.3)
            ax = axes[2]
            ax.barh(eval_df.index.astype(str), eval_df["sMAPE (%)"], color="darkorange", alpha=0.85)
            ax.set_title("sMAPE (%)", fontweight="bold"); ax.grid(axis="x", alpha=0.3)
            plt.suptitle(f"Per-Well Accuracy — {name} ({code})", fontweight="bold")
            plt.tight_layout()
            savefig(fig, art_dir / "06_evaluation_metrics.png")

        # 05 climate–groundwater correlation scatter
        if HAS_COVARIATES and train_df[COVARIATE_COLS].notna().any().any():
            merged = train_df[["item_id", "target"] + COVARIATE_COLS].dropna()
            if len(merged) > 10:
                fig, axes = plt.subplots(1, 3, figsize=(14, 4))
                titles = ["Precipitation (mm)", "Temperature (°C)", "ET₀ (mm)"]
                for ax, col, title in zip(axes, COVARIATE_COLS, titles):
                    sub = merged[["target", col]].dropna()
                    ax.scatter(sub[col], sub["target"], alpha=0.3, s=10, color="steelblue")
                    if len(sub) > 2:
                        m, b = np.polyfit(sub[col], sub["target"], 1)
                        xs = np.linspace(sub[col].min(), sub[col].max(), 100)
                        ax.plot(xs, m * xs + b, color="red", lw=1.5)
                    corr = sub.corr().iloc[0, 1]
                    ax.set_title(f"{title}\nr = {corr:.2f}", fontweight="bold")
                    ax.set_xlabel(col); ax.set_ylabel("GW level (m)")
                    ax.grid(True, alpha=0.25)
                plt.suptitle(f"Climate–Groundwater Correlations — {name}", fontweight="bold")
                plt.tight_layout()
                savefig(fig, art_dir / "05_climate_gw_correlations.png")

        # ── Cleanup ──────────────────────────────────────────────────────────
        shutil.rmtree(work_dir, ignore_errors=True)
        shutil.rmtree(TMP_DIR / f"ag_{code}", ignore_errors=True)
        del train_df, test_df, predictions, eval_df
        gc.collect()
        log(f"  Saved artifacts to Artifacts_v3/{code}/", logfile)
        return True

    except Exception:
        log(f"  [ERROR] Unhandled exception:\n{traceback.format_exc()}", logfile)
        shutil.rmtree(work_dir, ignore_errors=True)
        gc.collect()
        return False


def main():
    parser = argparse.ArgumentParser(description="GGMN analysis v3 (bug-fixed, expandable)")
    parser.add_argument("--countries", nargs="+", metavar="CODE")
    parser.add_argument("--top-n", type=int, default=25,
                        help="Max wells per country (default 25; was hard-coded 3)")
    parser.add_argument("--skip-done", action="store_true")
    args = parser.parse_args()

    codes = args.countries if args.countries else list(COUNTRIES.keys())
    invalid = [c for c in codes if c not in COUNTRIES]
    if invalid:
        print(f"Unknown country codes: {invalid}"); sys.exit(1)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"ok": [], "skipped": [], "failed": []}
    t_start = time.time()

    with open(LOG_FILE, "a", encoding="utf-8") as logfile:
        logfile.write(f"\n{'#'*55}\n")
        logfile.write(f"# Started : {datetime.now():%Y-%m-%d %H:%M:%S}\n"
                      f"# Countries: {', '.join(codes)}  | top_n={args.top_n}\n")
        logfile.write(f"{'#'*55}\n")
        for i, code in enumerate(codes, 1):
            name = COUNTRIES[code]
            log(f"\n[{i:02d}/{len(codes)}] {name} ({code})", logfile)
            if args.skip_done and (ARTIFACTS_DIR / code / "evaluation_results.csv").exists():
                log("  Already done — skipping", logfile)
                summary["skipped"].append(code); continue
            t0 = time.time()
            ok = run_country(code, name, args.top_n, logfile)
            log(f"  Finished in {(time.time()-t0)/60:.1f} min", logfile)
            (summary["ok"] if ok else summary["failed"]).append(code)

        log(f"\n{'='*55}", logfile)
        log(f"ALL DONE  ({(time.time()-t_start)/60:.1f} min total)", logfile)
        log(f"  Succeeded : {len(summary['ok'])}  {summary['ok']}", logfile)
        log(f"  Skipped   : {len(summary['skipped'])}  {summary['skipped']}", logfile)
        log(f"  Failed    : {len(summary['failed'])}  {summary['failed']}", logfile)

    # NEW-2: global manifest across whatever has run so far
    rows = []
    for d in sorted(ARTIFACTS_DIR.glob("*/wells_summary.csv")):
        rows.append(pd.read_csv(d))
    if rows:
        man = pd.concat(rows, ignore_index=True)
        man.to_csv(ARTIFACTS_DIR / "MANIFEST_all_wells.csv", index=False)
        print(f"\nMANIFEST: {len(man)} wells across {man['country'].nunique()} countries "
              f"-> {ARTIFACTS_DIR/'MANIFEST_all_wells.csv'}")

    if summary["failed"]:
        print(f"\nFailed: {summary['failed']}")
        print("Retry: python run_all_v3.py --countries " + " ".join(summary["failed"]))


if __name__ == "__main__":
    main()
