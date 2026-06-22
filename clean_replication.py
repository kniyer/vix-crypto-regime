# Copyright K. Iyer 2026 - Math & Markets - http://mathandmarkets.com
# =============================================================================
# CLEAN CRYPTO-VIX REPLICATION (post-correction)
# -----------------------------------------------------------------------------
# Replaces the original Yahoo-data backtester after the lookahead bias was
# identified.  This version:
#
#   * Pulls hourly BTC/ETH spot data from THREE independent exchanges
#     (Binance USDT, Bitstamp USD, Gemini USD) at HOURLY UTC resolution.
#   * Constructs a strict no-lookahead overnight return for each NYSE session:
#         overnight(d) = ln( px @ 09:30 ET on d / px @ 16:00 ET on d-1 )
#     using ONLY price observations from the hourly bars.  No daily-proxy.
#   * Re-runs in-sample regressions, rolling OOS forecast, VIXY strategy,
#     and regime correlations on each exchange separately, plus an
#     equal-weighted multi-exchange consensus.
#
# Honest reporting: whatever the result is, it goes in.
# =============================================================================
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import pandas_market_calendars as mcal
import pytz

ET  = pytz.timezone("America/New_York")
UTC = pytz.UTC

START = pd.Timestamp("2018-01-02").normalize()
END   = pd.Timestamp("2025-12-31").normalize()

DATA_CLEAN = Path("/home/user/workspace/data/clean")
DATA_YAHOO = Path("/home/user/workspace/data")
RESULTS    = Path("/home/user/workspace/results/clean")
RESULTS.mkdir(parents=True, exist_ok=True)

COPYRIGHT = "# Copyright K. Iyer 2026 - Math & Markets - [http://mathandmarkets.com](http://mathandmarkets.com)\n"


def save_csv(df: pd.DataFrame, path: Path, **kwargs):
    with open(path, "w") as f:
        f.write(COPYRIGHT)
    df.to_csv(path, mode="a", **kwargs)


# -----------------------------------------------------------------------------
# 1. Loaders (handle CDD's quirks: watermark row + mixed unix epoch)
# -----------------------------------------------------------------------------
def load_cdd_hourly(path: Path) -> pd.DataFrame:
    """
    Load a CryptoDataDownload hourly file.  Skip watermark row.
    Use the 'date' column (UTC string), not 'unix', to avoid the
    seconds-vs-milliseconds mixed-epoch issue.
    Returns DataFrame indexed by UTC timestamp, with single 'close' column.
    """
    df = pd.read_csv(path, skiprows=1)
    # Normalize column names
    cols_lower = {c: c.lower() for c in df.columns}
    df.rename(columns=cols_lower, inplace=True)
    # 'date' column carries the UTC timestamp as a string
    if "date" not in df.columns:
        raise ValueError(f"{path}: no 'date' column found, got {df.columns.tolist()}")
    df["ts"] = pd.to_datetime(df["date"], utc=True, format="mixed")
    df = df.set_index("ts").sort_index()
    df = df[["close"]].astype(float)
    df = df[~df.index.duplicated(keep="last")]
    return df


def load_yahoo_daily(path: Path) -> pd.DataFrame:
    """Load Yahoo daily (skip our '# Copyright' header if present)."""
    df = pd.read_csv(path, index_col=0, parse_dates=True, comment="#")
    df.index = pd.to_datetime(df.index).normalize()
    return df


def nyse_sessions() -> pd.DatetimeIndex:
    cal = mcal.get_calendar("NYSE")
    sched = cal.schedule(start_date=START, end_date=END)
    return pd.DatetimeIndex(sched.index).normalize()


# -----------------------------------------------------------------------------
# 2. Strict no-lookahead overnight return
# -----------------------------------------------------------------------------
def hourly_overnight_returns(px_utc: pd.DataFrame, sessions: pd.DatetimeIndex,
                              label: str) -> pd.DataFrame:
    """
    For each NYSE session date d (interpreted as ET calendar date):
        close_prev = price observed at 16:00 ET on previous session
        open_curr  = price observed at 09:30 ET on session d
        overnight  = ln(open_curr / close_prev)
        trading    = ln(close@16:00_ET_d / open_curr)
        c2c        = ln(close@16:00_ET_d / close@16:00_ET_prev)

    Price observations use the hourly bar AT OR JUST AFTER the target ET clock
    time, converted to UTC.  We require the matched UTC timestamp to be within
    +/- 75 minutes of the target (hourly bars, so worst case is 60 min).
    """
    px = px_utc["close"].copy().dropna()

    # Helper: nearest at-or-after observation, with tolerance
    def lookup(target_utc: pd.Timestamp, tol_min: int = 75):
        # index method='bfill' = nearest at or after
        idx = px.index.get_indexer([target_utc], method="bfill")[0]
        if idx == -1:
            return np.nan
        ts = px.index[idx]
        if abs((ts - target_utc).total_seconds()) > tol_min * 60:
            return np.nan
        return float(px.iloc[idx])

    rows = []
    sessions_sorted = sessions.sort_values()
    prev_close_price = np.nan
    prev_session = None

    for d in sessions_sorted:
        # ET session times
        d_et = pd.Timestamp(d.date(), tz=ET)
        open_et  = d_et + pd.Timedelta(hours=9,  minutes=30)
        close_et = d_et + pd.Timedelta(hours=16, minutes=0)
        # Convert to UTC for lookup
        open_utc  = open_et.tz_convert(UTC)
        close_utc = close_et.tz_convert(UTC)

        open_px  = lookup(open_utc)
        close_px = lookup(close_utc)

        if prev_session is not None and not np.isnan(prev_close_price) and not np.isnan(open_px):
            overnight = np.log(open_px / prev_close_price)
        else:
            overnight = np.nan

        if not np.isnan(open_px) and not np.isnan(close_px):
            trading = np.log(close_px / open_px)
        else:
            trading = np.nan

        if prev_session is not None and not np.isnan(prev_close_price) and not np.isnan(close_px):
            c2c = np.log(close_px / prev_close_price)
        else:
            c2c = np.nan

        rows.append({
            "date":      d.normalize(),
            f"{label}_open_px":  open_px,
            f"{label}_close_px": close_px,
            f"{label}_overnight": overnight,
            f"{label}_trading":   trading,
            f"{label}_c2c":       c2c,
        })

        if not np.isnan(close_px):
            prev_close_price = close_px
            prev_session = d

    out = pd.DataFrame(rows).set_index("date")
    return out[[f"{label}_overnight", f"{label}_trading", f"{label}_c2c"]]


# -----------------------------------------------------------------------------
# 3. VIX, SPX futures, VIXY (Yahoo daily — these timestamps ARE honest)
# -----------------------------------------------------------------------------
def build_vix_returns(vix_daily: pd.DataFrame) -> pd.DataFrame:
    df = vix_daily.copy()
    out = pd.DataFrame(index=df.index)
    out["vix_overnight"] = np.log(df["Open"]  / df["Close"].shift(1))
    out["vix_trading"]   = np.log(df["Close"] / df["Open"])
    out["vix_c2c"]       = np.log(df["Close"] / df["Close"].shift(1))
    out["vix_level"]     = df["Close"]
    return out


def build_spx_overnight(es_daily: pd.DataFrame) -> pd.Series:
    df = es_daily.copy()
    s = np.log(df["Open"] / df["Close"].shift(1))
    s.name = "spx_fut_overnight"
    return s


def build_vixy_trading_return(vixy_daily: pd.DataFrame) -> pd.Series:
    df = vixy_daily.copy()
    s = np.log(df["Close"] / df["Open"])
    s.name = "vixy_trading_ret"
    return s


# FOMC dates 2018-2025 (regular scheduled meeting dates per Fed calendar)
FOMC_DATES = pd.to_datetime([
    # 2018
    "2018-01-31","2018-03-21","2018-05-02","2018-06-13","2018-08-01","2018-09-26","2018-11-08","2018-12-19",
    # 2019
    "2019-01-30","2019-03-20","2019-05-01","2019-06-19","2019-07-31","2019-09-18","2019-10-30","2019-12-11",
    # 2020
    "2020-01-29","2020-03-18","2020-04-29","2020-06-10","2020-07-29","2020-09-16","2020-11-05","2020-12-16",
    # 2021
    "2021-01-27","2021-03-17","2021-04-28","2021-06-16","2021-07-28","2021-09-22","2021-11-03","2021-12-15",
    # 2022
    "2022-01-26","2022-03-16","2022-05-04","2022-06-15","2022-07-27","2022-09-21","2022-11-02","2022-12-14",
    # 2023
    "2023-02-01","2023-03-22","2023-05-03","2023-06-14","2023-07-26","2023-09-20","2023-11-01","2023-12-13",
    # 2024
    "2024-01-31","2024-03-20","2024-05-01","2024-06-12","2024-07-31","2024-09-18","2024-11-07","2024-12-18",
    # 2025
    "2025-01-29","2025-03-19","2025-05-07","2025-06-18","2025-07-30","2025-09-17","2025-10-29","2025-12-10",
])


# -----------------------------------------------------------------------------
# 4. Assemble panel
# -----------------------------------------------------------------------------
def build_panel():
    print("Loading hourly crypto data from CDD...")
    sources = {
        "binance_btc":  DATA_CLEAN / "Binance_BTCUSDT_1h.csv",
        "binance_eth":  DATA_CLEAN / "Binance_ETHUSDT_1h.csv",
        "bitstamp_btc": DATA_CLEAN / "Bitstamp_BTCUSD_1h.csv",
        "bitstamp_eth": DATA_CLEAN / "Bitstamp_ETHUSD_1h.csv",
        "gemini_btc":   DATA_CLEAN / "Gemini_BTCUSD_1h.csv",
        "gemini_eth":   DATA_CLEAN / "Gemini_ETHUSD_1h.csv",
    }
    sessions = nyse_sessions()
    print(f"NYSE sessions: {len(sessions)} from {sessions.min().date()} to {sessions.max().date()}")

    frames = []
    for label, path in sources.items():
        px = load_cdd_hourly(path)
        print(f"  {label}: {len(px):,} hourly bars, {px.index.min()} -> {px.index.max()}")
        rets = hourly_overnight_returns(px, sessions, label)
        coverage = rets[f"{label}_overnight"].notna().sum()
        print(f"    -> {coverage:,} valid overnight returns")
        frames.append(rets)

    print("\nLoading VIX, SPX futures, VIXY (Yahoo daily)...")
    vix = build_vix_returns(load_yahoo_daily(DATA_YAHOO / "VIX_d.csv"))
    spx = build_spx_overnight(load_yahoo_daily(DATA_YAHOO / "ES_F_d.csv"))
    vixy = build_vixy_trading_return(load_yahoo_daily(DATA_YAHOO / "VIXY_d.csv"))

    panel = pd.concat(frames + [vix, spx, vixy], axis=1)
    panel = panel.loc[START:END]
    # Need VIX trading return as target
    panel = panel.dropna(subset=["vix_trading"])

    # FOMC dummy
    panel["fomc"] = panel.index.normalize().isin(FOMC_DATES).astype(float)
    # Post-holiday dummy (first session after a market closure)
    nyse_idx = pd.DatetimeIndex(sessions).sort_values()
    diffs = nyse_idx.to_series().diff().dt.days
    post_holiday = nyse_idx[diffs > 1]
    panel["post_holiday"] = panel.index.normalize().isin(post_holiday).astype(float)

    print(f"\nFinal panel: {len(panel):,} rows  ({panel.index.min().date()} -> {panel.index.max().date()})")
    return panel


# -----------------------------------------------------------------------------
# 5. Regressions
# -----------------------------------------------------------------------------
def run_regression(y: pd.Series, X: pd.DataFrame, lags: int = 5):
    df = pd.concat([y, X], axis=1).dropna()
    if len(df) < 50:
        return None
    yv = df.iloc[:, 0]
    Xv = sm.add_constant(df.iloc[:, 1:])
    return sm.OLS(yv, Xv).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def regression_table(panel: pd.DataFrame):
    """
    For each exchange, run:
        Baseline (controls only):          vix_overnight + spx_fut_overnight + fomc + post_holiday
        + BTC overnight:                   add btc_overnight
        + ETH overnight:                   add eth_overnight
        + Both BTC & ETH overnight:        add both
    """
    controls = ["vix_overnight","spx_fut_overnight","fomc","post_holiday"]
    rows = []
    summary_rows = []
    exchanges = ["binance","bitstamp","gemini"]
    for exch in exchanges:
        btc = f"{exch}_btc_overnight"
        eth = f"{exch}_eth_overnight"
        if btc not in panel.columns:
            continue
        specs = {
            "Baseline": controls,
            "+ BTC":    [btc] + controls,
            "+ ETH":    [eth] + controls,
            "+ Both":   [btc, eth] + controls,
        }
        for spec_name, cols in specs.items():
            m = run_regression(panel["vix_trading"], panel[cols])
            if m is None:
                continue
            summary_rows.append({
                "exchange": exch, "spec": spec_name,
                "n": int(m.nobs), "R2": m.rsquared, "adjR2": m.rsquared_adj,
            })
            for k in cols:
                if k in m.params.index:
                    rows.append({
                        "exchange": exch, "spec": spec_name, "regressor": k,
                        "coef": m.params[k], "tstat": m.tvalues[k], "pval": m.pvalues[k],
                    })
    return pd.DataFrame(rows), pd.DataFrame(summary_rows)


# -----------------------------------------------------------------------------
# 6. Rolling OOS forecast
# -----------------------------------------------------------------------------
def rolling_oos(panel: pd.DataFrame, crypto_cols: list[str], controls: list[str],
                  window: int = 666, label: str = "model"):
    """
    Walk-forward: estimate on rolling window, forecast 1 day ahead.
    Returns DataFrame with predictions and actuals.
    """
    cols = ["vix_trading"] + crypto_cols + controls
    df = panel[cols].dropna()
    if len(df) < window + 50:
        return pd.DataFrame()
    preds = []
    for i in range(window, len(df)):
        tr = df.iloc[i-window:i]
        te = df.iloc[i:i+1]
        Xtr = sm.add_constant(tr[crypto_cols + controls])
        ytr = tr["vix_trading"]
        try:
            m = sm.OLS(ytr, Xtr).fit()
        except Exception:
            continue
        Xte = sm.add_constant(te[crypto_cols + controls], has_constant="add")
        Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0)
        yhat = float(m.predict(Xte).iloc[0])
        preds.append({
            "date": te.index[0],
            f"{label}_yhat": yhat,
            "vix_trading": float(te["vix_trading"].iloc[0]),
        })
    return pd.DataFrame(preds).set_index("date")


def diebold_mariano(e1: pd.Series, e2: pd.Series, h: int = 1) -> tuple[float, float]:
    """DM stat on squared-loss differential."""
    d = (e1**2) - (e2**2)
    d = d.dropna()
    n = len(d)
    if n < 30:
        return np.nan, np.nan
    mean_d = d.mean()
    # HAC variance (Newey-West)
    L = int(np.floor(4 * (n/100)**(2/9)))
    gamma = [d.var(ddof=0)]
    for k in range(1, L+1):
        gk = ((d - d.mean()) * (d.shift(k) - d.mean())).dropna().mean()
        gamma.append(gk)
    var_d = gamma[0] + 2 * sum((1 - k/(L+1)) * gamma[k] for k in range(1, L+1))
    if var_d <= 0:
        return np.nan, np.nan
    dm = mean_d / np.sqrt(var_d / n)
    from scipy.stats import norm
    pval = 2 * (1 - norm.cdf(abs(dm)))
    return float(dm), float(pval)


def oos_summary(panel: pd.DataFrame):
    controls = ["vix_overnight","spx_fut_overnight","fomc","post_holiday"]
    # Baseline: AR(1) on vix_trading
    df_full = panel[["vix_trading"] + controls].dropna().copy()
    df_full["vix_trading_lag"] = df_full["vix_trading"].shift(1)
    df_full = df_full.dropna()

    # Run baseline rolling AR(1)
    win = 666
    base_preds = []
    for i in range(win, len(df_full)):
        tr = df_full.iloc[i-win:i]
        te = df_full.iloc[i:i+1]
        Xtr = sm.add_constant(tr[["vix_trading_lag"] + controls])
        m = sm.OLS(tr["vix_trading"], Xtr).fit()
        Xte = sm.add_constant(te[["vix_trading_lag"] + controls], has_constant="add")
        Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0)
        base_preds.append({
            "date": te.index[0],
            "baseline_yhat": float(m.predict(Xte).iloc[0]),
            "vix_trading": float(te["vix_trading"].iloc[0]),
        })
    base = pd.DataFrame(base_preds).set_index("date")

    rows = []
    forecasts = {"baseline": base.copy()}
    for exch in ["binance","bitstamp","gemini"]:
        btc = f"{exch}_btc_overnight"
        eth = f"{exch}_eth_overnight"
        if btc not in panel.columns:
            continue
        aug = rolling_oos(panel, [btc, eth], controls, window=win, label=exch)
        if aug.empty:
            continue
        merged = base.join(aug[[f"{exch}_yhat"]], how="inner")
        # OOS metrics
        e_base = merged["vix_trading"] - merged["baseline_yhat"]
        e_aug  = merged["vix_trading"] - merged[f"{exch}_yhat"]
        mse_base = (e_base**2).mean()
        mse_aug  = (e_aug**2).mean()
        mae_base = e_base.abs().mean()
        mae_aug  = e_aug.abs().mean()
        # OOS R^2 vs zero
        ss_tot = (merged["vix_trading"]**2).sum()
        r2_base = 1 - (e_base**2).sum()/ss_tot
        r2_aug  = 1 - (e_aug**2).sum()/ss_tot
        dm_stat, dm_p = diebold_mariano(e_base, e_aug)
        rows.append({
            "exchange": exch, "n": len(merged),
            "mse_base": mse_base, "mse_aug": mse_aug,
            "mae_base": mae_base, "mae_aug": mae_aug,
            "oos_r2_base": r2_base, "oos_r2_aug": r2_aug,
            "dm_stat": dm_stat, "dm_pval": dm_p,
        })
        forecasts[exch] = merged

    return pd.DataFrame(rows), forecasts


# -----------------------------------------------------------------------------
# 7. Strategy backtest
# -----------------------------------------------------------------------------
def vixy_strategy(forecasts_one: pd.DataFrame, vixy: pd.Series,
                   yhat_col: str, cost_bps: float = 25.0):
    """
    Daily: long VIXY if yhat>0, short if <0.
    cost_bps applied per side on each position change.
    """
    df = forecasts_one[[yhat_col]].join(vixy.to_frame("vixy_ret"), how="inner").dropna()
    df["pos"] = np.sign(df[yhat_col])
    df["pos_change"] = df["pos"].diff().abs().fillna(2.0)  # initial entry = 2 sides
    df["gross_ret"] = df["pos"] * df["vixy_ret"]
    df["cost"] = df["pos_change"] * (cost_bps / 10000.0)
    df["net_ret"] = df["gross_ret"] - df["cost"]
    return df


def perf_stats(rets: pd.Series, label: str) -> dict:
    rets = rets.dropna()
    if len(rets) < 30:
        return {"label": label, "n": len(rets)}
    ann_ret = rets.mean() * 252
    ann_vol = rets.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    equity = rets.cumsum()
    peak = equity.cummax()
    dd = equity - peak
    max_dd = dd.min()
    hit = (rets > 0).mean()
    return {
        "label": label, "n": len(rets),
        "ann_return": float(ann_ret), "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "max_drawdown_logret": float(max_dd),
        "hit_rate": float(hit),
    }


# -----------------------------------------------------------------------------
# 8. Regime correlations
# -----------------------------------------------------------------------------
def regime_correlations(panel: pd.DataFrame, pct: float = 0.80):
    cols = []
    for exch in ["binance","bitstamp","gemini"]:
        cols.extend([f"{exch}_btc_overnight", f"{exch}_eth_overnight"])
    cols += ["spx_fut_overnight","vix_overnight","vix_trading","vix_level"]
    cols = [c for c in cols if c in panel.columns]
    sub = panel[cols].dropna()
    thresh = np.nanquantile(panel["vix_level"], pct)
    hi = sub[sub["vix_level"] >= thresh]
    lo = sub[sub["vix_level"] <  thresh]
    return sub.corr(), hi.corr(), lo.corr(), thresh, len(hi), len(lo)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    print("="*80)
    print("CLEAN CRYPTO -> VIX REPLICATION")
    print("="*80)

    panel = build_panel()
    save_csv(panel, RESULTS / "panel.csv")
    print(f"\nSaved panel to {RESULTS / 'panel.csv'}")

    # -----------------------------------
    # Sanity: contemporaneous correlation
    # -----------------------------------
    print("\n" + "="*80)
    print("SANITY: same-day correlation of overnight signal with VIX trading return")
    print("(must NOT be much stronger than the prediction it's supposed to drive)")
    print("="*80)
    corrs = []
    for exch in ["binance","bitstamp","gemini"]:
        for asset in ["btc","eth"]:
            col = f"{exch}_{asset}_overnight"
            if col not in panel.columns:
                continue
            c = panel[[col, "vix_trading"]].dropna().corr().iloc[0,1]
            corrs.append({"signal": col, "corr_with_vix_trading": c})
    corr_df = pd.DataFrame(corrs)
    print(corr_df.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    save_csv(corr_df, RESULTS / "samedaycorr.csv", index=False)

    # -----------------------------------
    # In-sample regressions
    # -----------------------------------
    print("\n" + "="*80)
    print("IN-SAMPLE REGRESSIONS  (HAC SE, 5 lags)")
    print("="*80)
    reg_rows, reg_summary = regression_table(panel)
    print("\n--- Crypto coefficients (the only ones that matter for our hypothesis) ---")
    crypto = reg_rows[reg_rows["regressor"].str.contains("_btc_overnight|_eth_overnight")]
    for exch in crypto["exchange"].unique():
        print(f"\n{exch.upper()}")
        sub = crypto[crypto["exchange"]==exch][["spec","regressor","coef","tstat","pval"]]
        print(sub.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print("\n--- R^2 summary ---")
    print(reg_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    save_csv(reg_rows, RESULTS / "regression_coefs.csv", index=False)
    save_csv(reg_summary, RESULTS / "regression_summary.csv", index=False)

    # -----------------------------------
    # Out-of-sample
    # -----------------------------------
    print("\n" + "="*80)
    print("OUT-OF-SAMPLE: rolling 666-day window, baseline AR(1)+controls vs crypto-augmented")
    print("="*80)
    oos_df, forecasts = oos_summary(panel)
    print(oos_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    save_csv(oos_df, RESULTS / "oos_summary.csv", index=False)
    for k,v in forecasts.items():
        save_csv(v, RESULTS / f"oos_forecasts_{k}.csv")

    # -----------------------------------
    # Strategy
    # -----------------------------------
    print("\n" + "="*80)
    print("VIXY LONG/SHORT STRATEGY (sign of forecast, 25bp round-trip cost)")
    print("="*80)
    vixy = panel["vixy_trading_ret"]
    strat_rows = []
    daily_returns = {}
    for exch in ["binance","bitstamp","gemini"]:
        if exch not in forecasts:
            continue
        f1 = forecasts[exch]
        # The forecasts DataFrame has 'baseline_yhat' AND f"{exch}_yhat" — use the augmented one
        sdf = vixy_strategy(f1, vixy, f"{exch}_yhat", cost_bps=25.0)
        if sdf.empty:
            continue
        gross = perf_stats(sdf["gross_ret"], f"{exch}_gross")
        net   = perf_stats(sdf["net_ret"],   f"{exch}_net25bp")
        strat_rows.append(gross)
        strat_rows.append(net)
        daily_returns[exch] = sdf
        save_csv(sdf, RESULTS / f"strategy_daily_{exch}.csv")

    # Multi-exchange consensus: average yhat across exchanges, signal direction
    common_dates = None
    yhat_cols = []
    consensus_df = pd.DataFrame()
    for exch in ["binance","bitstamp","gemini"]:
        if exch not in forecasts: continue
        col = f"{exch}_yhat"
        if col in forecasts[exch].columns:
            tmp = forecasts[exch][[col]].copy()
            consensus_df = tmp if consensus_df.empty else consensus_df.join(tmp, how="inner")
            yhat_cols.append(col)
    if not consensus_df.empty and len(yhat_cols) >= 2:
        consensus_df["consensus_yhat"] = consensus_df[yhat_cols].mean(axis=1)
        cdf = vixy_strategy(consensus_df, vixy, "consensus_yhat", cost_bps=25.0)
        if not cdf.empty:
            strat_rows.append(perf_stats(cdf["gross_ret"], "consensus_gross"))
            strat_rows.append(perf_stats(cdf["net_ret"],   "consensus_net25bp"))
            save_csv(cdf, RESULTS / "strategy_daily_consensus.csv")
            daily_returns["consensus"] = cdf

    strat_df = pd.DataFrame(strat_rows)
    print(strat_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    save_csv(strat_df, RESULTS / "strategy_performance.csv", index=False)

    # -----------------------------------
    # Regime correlations
    # -----------------------------------
    print("\n" + "="*80)
    print("REGIME CORRELATIONS  (80th percentile VIX threshold)")
    print("="*80)
    corr_all, corr_hi, corr_lo, thr, n_hi, n_lo = regime_correlations(panel)
    print(f"VIX 80th-pctile threshold = {thr:.2f}   n_hi = {n_hi}   n_lo = {n_lo}")
    # Show just the correlation of each crypto-overnight with vix_trading
    rows = []
    for exch in ["binance","bitstamp","gemini"]:
        for asset in ["btc","eth"]:
            col = f"{exch}_{asset}_overnight"
            if col not in corr_all.index: continue
            rows.append({
                "signal": col,
                "corr_all":   corr_all.at[col, "vix_trading"],
                "corr_lowvol":corr_lo.at[col, "vix_trading"],
                "corr_highvol": corr_hi.at[col, "vix_trading"],
            })
    regime_df = pd.DataFrame(rows)
    print(regime_df.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    save_csv(regime_df, RESULTS / "regime_correlations.csv", index=False)
    save_csv(corr_all,   RESULTS / "corr_full.csv")
    save_csv(corr_hi,    RESULTS / "corr_highvol.csv")
    save_csv(corr_lo,    RESULTS / "corr_lowvol.csv")

    print("\n" + "="*80)
    print("DONE — see /home/user/workspace/results/clean/")
    print("="*80)

    return panel, reg_rows, reg_summary, oos_df, strat_df, regime_df


if __name__ == "__main__":
    main()
