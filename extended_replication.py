# Copyright K. Iyer 2026 - Math & Markets - http://mathandmarkets.com
# =============================================================================
# EXTENDED CRYPTO-VIX MODEL  (post-correction, additional predictors)
# -----------------------------------------------------------------------------
# Extends clean_replication.py by adding three additional regressors to the
# augmented model and re-running the full pipeline (regression, OOS, strategy):
#   1. nik_overnight       — Nikkei 225 close-to-close (Asian session)
#                            available before NY open
#   2. vix_trading_lag1    — yesterday's VIX trading-hour return  (Bevilacqua
#                            "Breaking VIX at Open" cross-autocorrelation)
#   3. log_vix_level_lag1  — log VIX level on day d-1 (mean reversion)
#
# Produces baseline-clean vs extended comparison tables and saves all outputs
# under results/extended/.
# =============================================================================
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

# Pull all helpers from the clean replication
sys.path.insert(0, "/home/user/workspace")
import clean_replication as CR

RESULTS = Path("/home/user/workspace/results/extended")
RESULTS.mkdir(parents=True, exist_ok=True)
DATA_YAHOO = Path("/home/user/workspace/data")


# -----------------------------------------------------------------------------
# 1. Build extended panel
# -----------------------------------------------------------------------------
def load_nikkei() -> pd.Series:
    """Nikkei close-to-close return, available before NY open on the SAME day."""
    df = CR.load_yahoo_daily(DATA_YAHOO / "N225_d.csv")
    # Nikkei Tokyo close ~ 15:00 JST = 01:00 ET (same day), so its return on date d
    # is information available before the NY 09:30 open on day d.
    s = np.log(df["Close"] / df["Close"].shift(1))
    s.name = "nik_overnight"
    return s


def build_extended_panel() -> pd.DataFrame:
    panel = CR.build_panel()
    # Nikkei: same-day, available pre-NY-open (no shift needed; dates are
    # already aligned to the trading session through CR.build_panel which uses
    # the NYSE calendar — Nikkei date d aligns to the same d).
    nik = load_nikkei()
    panel = panel.join(nik, how="left")

    # Lagged VIX trading return (yesterday's open->close move)
    panel["vix_trading_lag1"] = panel["vix_trading"].shift(1)

    # Lagged log VIX level (mean reversion: high vix yesterday -> negative trading return today on avg)
    panel["log_vix_level_lag1"] = np.log(panel["vix_level"]).shift(1)

    return panel


# -----------------------------------------------------------------------------
# 2. Regressions: baseline (clean) vs extended
# -----------------------------------------------------------------------------
def regression_table_extended(panel: pd.DataFrame):
    """
    Compare the original 'clean' augmented spec (crypto + vix_overnight + spx_fut + fomc + post_holiday)
    against an extended spec adding three new predictors.
    """
    base_controls = ["vix_overnight", "spx_fut_overnight", "fomc", "post_holiday"]
    new_predictors = ["nik_overnight", "vix_trading_lag1", "log_vix_level_lag1"]
    extended_controls = base_controls + new_predictors

    rows = []
    summary_rows = []
    for exch in ["binance", "bitstamp", "gemini"]:
        btc = f"{exch}_btc_overnight"
        eth = f"{exch}_eth_overnight"
        if btc not in panel.columns:
            continue
        specs = {
            "Clean (BTC+ETH)":    [btc, eth] + base_controls,
            "Extended (BTC+ETH)": [btc, eth] + extended_controls,
            # ablations: what each new predictor adds on its own
            "+ Nikkei only":      [btc, eth] + base_controls + ["nik_overnight"],
            "+ VIX-trading-lag1": [btc, eth] + base_controls + ["vix_trading_lag1"],
            "+ log-VIX-level-lag1": [btc, eth] + base_controls + ["log_vix_level_lag1"],
        }
        for spec_name, cols in specs.items():
            m = CR.run_regression(panel["vix_trading"], panel[cols])
            if m is None:
                continue
            summary_rows.append({
                "exchange": exch, "spec": spec_name,
                "n": int(m.nobs), "R2": m.rsquared, "adjR2": m.rsquared_adj,
                "aic": m.aic, "bic": m.bic,
            })
            for k in cols:
                if k in m.params.index:
                    rows.append({
                        "exchange": exch, "spec": spec_name, "regressor": k,
                        "coef": m.params[k], "tstat": m.tvalues[k], "pval": m.pvalues[k],
                    })
    return pd.DataFrame(rows), pd.DataFrame(summary_rows)


# -----------------------------------------------------------------------------
# 3. Rolling OOS with extended controls
# -----------------------------------------------------------------------------
def oos_summary_extended(panel: pd.DataFrame, window: int = 666):
    base_controls = ["vix_overnight", "spx_fut_overnight", "fomc", "post_holiday"]
    new_predictors = ["nik_overnight", "vix_trading_lag1", "log_vix_level_lag1"]
    extended_controls = base_controls + new_predictors

    # AR(1)+controls baseline
    df_full = panel[["vix_trading"] + base_controls].dropna().copy()
    df_full["vix_trading_lag"] = df_full["vix_trading"].shift(1)
    df_full = df_full.dropna()
    base_preds = []
    for i in range(window, len(df_full)):
        tr = df_full.iloc[i - window:i]
        te = df_full.iloc[i:i + 1]
        Xtr = sm.add_constant(tr[["vix_trading_lag"] + base_controls])
        m = sm.OLS(tr["vix_trading"], Xtr).fit()
        Xte = sm.add_constant(te[["vix_trading_lag"] + base_controls], has_constant="add")
        Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0)
        base_preds.append({
            "date": te.index[0],
            "baseline_yhat": float(m.predict(Xte).iloc[0]),
            "vix_trading": float(te["vix_trading"].iloc[0]),
        })
    base = pd.DataFrame(base_preds).set_index("date")

    rows = []
    forecasts = {"baseline": base.copy()}
    for exch in ["binance", "bitstamp", "gemini"]:
        btc = f"{exch}_btc_overnight"
        eth = f"{exch}_eth_overnight"
        if btc not in panel.columns:
            continue
        # CLEAN augmented (matching the published clean replication)
        clean = CR.rolling_oos(panel, [btc, eth], base_controls, window=window, label=f"{exch}_clean")
        # EXTENDED augmented (clean + 3 new predictors)
        ext = CR.rolling_oos(panel, [btc, eth], extended_controls, window=window, label=f"{exch}_ext")
        if clean.empty or ext.empty:
            continue
        merged = base.join(clean[[f"{exch}_clean_yhat"]], how="inner").join(ext[[f"{exch}_ext_yhat"]], how="inner")
        e_base = merged["vix_trading"] - merged["baseline_yhat"]
        e_cln  = merged["vix_trading"] - merged[f"{exch}_clean_yhat"]
        e_ext  = merged["vix_trading"] - merged[f"{exch}_ext_yhat"]
        ss_tot = (merged["vix_trading"] ** 2).sum()
        r2_base = 1 - (e_base ** 2).sum() / ss_tot
        r2_cln  = 1 - (e_cln ** 2).sum() / ss_tot
        r2_ext  = 1 - (e_ext ** 2).sum() / ss_tot
        dm_ce, dm_ce_p = CR.diebold_mariano(e_cln, e_ext)   # clean vs extended
        dm_be, dm_be_p = CR.diebold_mariano(e_base, e_ext)  # baseline vs extended
        rows.append({
            "exchange": exch, "n": len(merged),
            "oos_r2_baseline": r2_base,
            "oos_r2_clean":    r2_cln,
            "oos_r2_extended": r2_ext,
            "gain_clean_pp":    (r2_cln - r2_base) * 100,
            "gain_extended_pp": (r2_ext - r2_base) * 100,
            "dm_clean_vs_ext_stat": dm_ce, "dm_clean_vs_ext_pval": dm_ce_p,
            "dm_base_vs_ext_stat":  dm_be, "dm_base_vs_ext_pval":  dm_be_p,
        })
        forecasts[exch] = merged
    return pd.DataFrame(rows), forecasts


# -----------------------------------------------------------------------------
# 4. Strategy backtest: clean vs extended
# -----------------------------------------------------------------------------
def run_strategies(forecasts: dict, vixy: pd.Series):
    rows = []
    daily = {}
    for exch in ["binance", "bitstamp", "gemini"]:
        if exch not in forecasts:
            continue
        f1 = forecasts[exch]
        # Clean strategy (existing)
        sdf_cln = CR.vixy_strategy(f1, vixy, f"{exch}_clean_yhat", cost_bps=25.0)
        sdf_ext = CR.vixy_strategy(f1, vixy, f"{exch}_ext_yhat",   cost_bps=25.0)
        if not sdf_cln.empty:
            rows.append(CR.perf_stats(sdf_cln["gross_ret"], f"{exch}_clean_gross"))
            rows.append(CR.perf_stats(sdf_cln["net_ret"],   f"{exch}_clean_net25"))
        if not sdf_ext.empty:
            rows.append(CR.perf_stats(sdf_ext["gross_ret"], f"{exch}_ext_gross"))
            rows.append(CR.perf_stats(sdf_ext["net_ret"],   f"{exch}_ext_net25"))
        daily[exch] = {"clean": sdf_cln, "extended": sdf_ext}
        CR.save_csv(sdf_cln, RESULTS / f"strategy_daily_{exch}_clean.csv")
        CR.save_csv(sdf_ext, RESULTS / f"strategy_daily_{exch}_extended.csv")

    # Multi-exchange consensus on EXTENDED model
    ext_cols, consensus_df = [], pd.DataFrame()
    for exch in ["binance", "bitstamp", "gemini"]:
        if exch not in forecasts: continue
        col = f"{exch}_ext_yhat"
        if col in forecasts[exch].columns:
            tmp = forecasts[exch][[col]].copy()
            consensus_df = tmp if consensus_df.empty else consensus_df.join(tmp, how="inner")
            ext_cols.append(col)
    if not consensus_df.empty and len(ext_cols) >= 2:
        consensus_df["consensus_yhat"] = consensus_df[ext_cols].mean(axis=1)
        cdf = CR.vixy_strategy(consensus_df, vixy, "consensus_yhat", cost_bps=25.0)
        if not cdf.empty:
            rows.append(CR.perf_stats(cdf["gross_ret"], "consensus_ext_gross"))
            rows.append(CR.perf_stats(cdf["net_ret"],   "consensus_ext_net25"))
            CR.save_csv(cdf, RESULTS / "strategy_daily_consensus_extended.csv")
            daily["consensus"] = {"extended": cdf}

    return pd.DataFrame(rows), daily


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    print("=" * 80)
    print("EXTENDED CRYPTO -> VIX  (Nikkei + VIX-trading-lag1 + log-VIX-level-lag1)")
    print("=" * 80)

    panel = build_extended_panel()
    CR.save_csv(panel, RESULTS / "panel_extended.csv")

    # Sanity: same-day correlations of the new predictors with vix_trading
    print("\n--- Same-day correlations of NEW predictors with vix_trading ---")
    for col in ["nik_overnight", "vix_trading_lag1", "log_vix_level_lag1"]:
        c = panel[[col, "vix_trading"]].dropna().corr().iloc[0, 1]
        print(f"  {col:>22}  corr = {c:+.4f}   n = {panel[col].notna().sum():,}")

    # Regressions
    print("\n" + "=" * 80)
    print("IN-SAMPLE REGRESSIONS  (HAC SE, 5 lags)")
    print("=" * 80)
    reg_rows, reg_summary = regression_table_extended(panel)
    print("\n--- R² summary ---")
    print(reg_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    CR.save_csv(reg_rows,    RESULTS / "regression_coefs_extended.csv",   index=False)
    CR.save_csv(reg_summary, RESULTS / "regression_summary_extended.csv", index=False)
    # New-predictor coefs
    print("\n--- New-predictor coefficients (extended spec) ---")
    new = reg_rows[(reg_rows["spec"] == "Extended (BTC+ETH)") &
                   (reg_rows["regressor"].isin(["nik_overnight", "vix_trading_lag1", "log_vix_level_lag1"]))]
    print(new.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    # OOS
    print("\n" + "=" * 80)
    print("OUT-OF-SAMPLE: rolling 666-day window")
    print("=" * 80)
    oos_df, forecasts = oos_summary_extended(panel, window=666)
    print(oos_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    CR.save_csv(oos_df, RESULTS / "oos_summary_extended.csv", index=False)
    for k, v in forecasts.items():
        CR.save_csv(v, RESULTS / f"oos_forecasts_{k}.csv")

    # Strategy
    print("\n" + "=" * 80)
    print("STRATEGY: VIXY long/short, 25bp round-trip cost")
    print("=" * 80)
    vixy = panel["vixy_trading_ret"]
    strat_df, daily = run_strategies(forecasts, vixy)
    print(strat_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    CR.save_csv(strat_df, RESULTS / "strategy_performance_extended.csv", index=False)

    print("\n" + "=" * 80)
    print("DONE — see /home/user/workspace/results/extended/")
    print("=" * 80)

    return panel, reg_rows, reg_summary, oos_df, strat_df


if __name__ == "__main__":
    main()
