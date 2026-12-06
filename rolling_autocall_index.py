import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import erf
import yfinance as yf


# ==========================================
# 1. ROLLING PHOENIX AUTOCALLABLE ENGINE
# ==========================================
def run_rolling_phoenix_autocall_index(
    spot: pd.Series,
    rf_annual: pd.Series,
    lookback_days: int = 252,
    obs_step: int = 21,
    autocall_barrier: float = 1.00,
    coupon_barrier: float = 0.80,
    put_strike: float = 0.70,
    coupon_rate_per_period: float = 0.015,
    max_active_tranches: int = 12,
    tc_bps: float = 10.0,
    base_level: float = 100.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulates a systematic rolling Phoenix autocallable index on an underlying spot series.

    Each vintage (tranche) is struck every `obs_step` trading days using `lookback_days`
    rolling volatility to mark-to-market non-callable payoff/continuation value daily,
    with periodic autocall knock-out, conditional coupon memory, and European put
    downside at maturity (`lookback_days`).
    """
    idx = spot.index
    spot_arr = spot.to_numpy(dtype=float)
    rf_daily = (rf_annual.reindex(idx).ffill().bfill() / 252.0).to_numpy(dtype=float)

    # Rolling annualized volatility for clean mark-to-market valuation between observation dates
    daily_rets = pd.Series(spot_arr, index=idx).pct_change().fillna(0.0)
    vol_arr = (
        daily_rets.rolling(63, min_periods=20)
        .std()
        .bfill()
        .fillna(0.18)
        .to_numpy(dtype=float)
        * np.sqrt(252.0)
    )

    n_days = len(idx)
    active_tranches = []
    tranche_mtm_values = np.zeros(n_days, dtype=float)
    tranche_cashflows = np.zeros(n_days, dtype=float)
    tranche_turnover = np.zeros(n_days, dtype=float)
    active_count_arr = np.zeros(n_days, dtype=int)

    for t in range(60, n_days):
        s_t = spot_arr[t]
        r_t = rf_daily[t]
        vol_t = max(vol_arr[t], 0.05)

        # 1. Issue a new tranche at scheduled cadence if below max active cap
        if (t - 60) % obs_step == 0 and len(active_tranches) < max_active_tranches:
            tranche = {
                "issue_idx": t,
                "maturity_idx": min(t + lookback_days, n_days - 1),
                "spot_0": s_t,
                "notional": 1.0,
                "unpaid_coupons": 0,
                "prev_mtm": 1.0,
                "called": False,
            }
            active_tranches.append(tranche)
            tranche_turnover[t] += 1.0

        # 2. Update surviving tranches
        still_active = []
        total_mtm_t = 0.0
        total_cf_t = 0.0

        for tr in active_tranches:
            age = t - tr["issue_idx"]
            s_rel = s_t / tr["spot_0"]
            is_obs_day = (age > 0) and (age % obs_step == 0)
            is_maturity = t >= tr["maturity_idx"]

            # Observation check: coupon memory + autocall knock-out
            if is_obs_day and not tr["called"]:
                if s_rel >= coupon_barrier:
                    coupons_due = 1 + tr["unpaid_coupons"]
                    payout = tr["notional"] * coupons_due * coupon_rate_per_period
                    total_cf_t += payout
                    tr["unpaid_coupons"] = 0
                else:
                    tr["unpaid_coupons"] += 1

                if s_rel >= autocall_barrier and not is_maturity:
                    total_cf_t += tr["notional"]
                    tr["called"] = True
                    tranche_turnover[t] += tr["notional"]
                    continue

            # Maturity settlement
            if is_maturity:
                if s_rel < put_strike:
                    loss_frac = min(1.0, (put_strike - s_rel) / put_strike)
                    redemption = tr["notional"] * (1.0 - loss_frac)
                else:
                    redemption = tr["notional"]
                total_cf_t += redemption
                tr["called"] = True
                tranche_turnover[t] += tr["notional"]
                continue

            # Intraday / non-observation mark-to-market estimate
            rem_years = max((tr["maturity_idx"] - t) / 252.0, 1.0 / 252.0)
            expected_coupons = (
                (1 + tr["unpaid_coupons"]) * coupon_rate_per_period * min(rem_years * 4.0, 4.0)
            )
            downside_penalty = 0.0
            if s_rel < 1.0:
                z_score = (np.log(s_rel / put_strike) + 0.5 * vol_t**2 * rem_years) / (
                    vol_t * np.sqrt(rem_years)
                )
                prob_below_strike = 0.5 * (1.0 + erf(z_score / np.sqrt(2.0)))
                expected_loss = max(0.0, (put_strike - s_rel) / put_strike) * (1.0 - prob_below_strike)
                downside_penalty = expected_loss

            mtm_val = tr["notional"] * np.exp(-r_t * 252.0 * rem_years) * (
                1.0 + 0.5 * expected_coupons - downside_penalty
            )
            mtm_val = float(np.clip(mtm_val, 0.05, 1.15))
            total_mtm_t += mtm_val
            still_active.append(tr)

        active_tranches = still_active
        tranche_mtm_values[t] = total_mtm_t
        tranche_cashflows[t] = total_cf_t
        active_count_arr[t] = len(active_tranches)

    mtm_s = pd.Series(tranche_mtm_values, index=idx)
    cf_s = pd.Series(tranche_cashflows, index=idx)
    turn_s = pd.Series(tranche_turnover, index=idx)

    denom = mtm_s.shift(1).rolling(21, min_periods=5).mean().fillna(1.0).clip(lower=0.5)
    raw_tr_ret = ((mtm_s - mtm_s.shift(1).fillna(mtm_s)) + cf_s) / denom
    raw_tr_ret = raw_tr_ret.iloc[60:].clip(-0.15, 0.15)

    tc_drag = turn_s.reindex(raw_tr_ret.index).fillna(0.0) * (tc_bps / 10000.0) / denom.reindex(raw_tr_ret.index)
    tr_ret = (raw_tr_ret - tc_drag).fillna(0.0)
    rf_aligned = pd.Series(rf_daily, index=idx).reindex(tr_ret.index).fillna(0.0)
    er_ret = tr_ret - rf_aligned

    tr_index = base_level * (1.0 + tr_ret).cumprod()
    er_index = base_level * (1.0 + er_ret).cumprod()
    spot_rebased = base_level * (spot.reindex(tr_ret.index) / spot.reindex(tr_ret.index).iloc[0])

    out_df = pd.DataFrame(
        {
            "Phoenix_Autocall_TR_Index": tr_index,
            "Phoenix_Autocall_ER_Index": er_index,
            "Underlying_Spot_Rebased": spot_rebased,
            "Active_Tranches": pd.Series(active_count_arr, index=idx).reindex(tr_ret.index),
            "Daily_Cashflow_Yield": (cf_s.reindex(tr_ret.index) / denom.reindex(tr_ret.index)) * 100.0,
        },
        index=tr_ret.index,
    )

    tranche_summary = pd.DataFrame(
        {
            "MTM_Value": mtm_s.reindex(tr_ret.index),
            "Cashflows": cf_s.reindex(tr_ret.index),
        },
        index=tr_ret.index,
    )
    return out_df, tranche_summary


# ==========================================
# 2. METRICS & EXECUTION
# ==========================================
def calculate_metrics(series: pd.Series, rf_daily_aligned: pd.Series | None = None) -> dict:
    rets = series.pct_change().dropna()
    years = len(rets) / 252.0
    cagr = (series.iloc[-1] / series.iloc[0]) ** (1.0 / years) - 1.0
    ann_vol = rets.std() * np.sqrt(252.0)
    excess = rets - rf_daily_aligned.reindex(rets.index).fillna(0.0) if rf_daily_aligned is not None else rets
    sharpe = (excess.mean() * 252.0) / (ann_vol + 1e-12)
    dd = (series - series.cummax()) / series.cummax()
    max_dd = dd.min()
    return {
        "CAGR (%)": round(cagr * 100, 2),
        "Ann. Volatility (%)": round(ann_vol * 100, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Max Drawdown (%)": round(max_dd * 100, 2),
        "Calmar Ratio": round(cagr / abs(max_dd), 2),
    }


def main():
    print("1. Downloading S&P 500 (SPY) and 3-Month T-Bill (^IRX) data...")
    raw = yf.download(["SPY", "^IRX"], start="2017-01-01", auto_adjust=True, progress=False)["Close"]
    df = raw.dropna(subset=["SPY"]).ffill().bfill()

    spot = df["SPY"]
    rf_annual = (df["^IRX"] / 100.0).clip(lower=0.0)
    rf_daily = rf_annual / 252.0

    print("2. Simulating Rolling Phoenix Autocallable Index...")
    index_df, _ = run_rolling_phoenix_autocall_index(spot, rf_annual)

    print("\n=== ROLLING PHOENIX AUTOCALLABLE PERFORMANCE TEAR SHEET ===")
    summary = pd.DataFrame(
        {
            "Phoenix Autocall (ER)": calculate_metrics(index_df["Phoenix_Autocall_ER_Index"]),
            "Phoenix Autocall (TR)": calculate_metrics(index_df["Phoenix_Autocall_TR_Index"], rf_daily),
            "SPY Spot Benchmark (TR)": calculate_metrics(index_df["Underlying_Spot_Rebased"], rf_daily),
        }
    )
    print(summary)

    index_df.to_csv("rolling_autocall_index_levels.csv")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(
        index_df.index,
        index_df["Phoenix_Autocall_ER_Index"],
        label="Rolling Phoenix Autocall Index (ER)",
        lw=2.0,
        color="#1f77b4",
    )
    axes[0].plot(
        index_df.index,
        index_df["Phoenix_Autocall_TR_Index"],
        label="Rolling Phoenix Autocall Index (TR)",
        lw=1.4,
        color="#2ca02c",
    )
    axes[0].plot(
        index_df.index,
        index_df["Underlying_Spot_Rebased"],
        label="SPY Underlying Spot (Rebased = 100)",
        lw=1.2,
        alpha=0.75,
        color="#7f7f7f",
    )
    axes[0].set_title("Rolling Phoenix Autocallable Index vs. Underlying Spot", fontweight="bold")
    axes[0].set_ylabel("Index Level (Base = 100)")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        index_df.index,
        index_df["Active_Tranches"],
        label="Active Rolling Vintages",
        lw=1.5,
        color="#d62728",
    )
    axes[1].set_title("Active Autocallable Tranches Over Time", fontweight="bold")
    axes[1].set_ylabel("Active Tranches")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("project1_rolling_autocall_summary.png", dpi=150)
    print("\nSaved 'project1_rolling_autocall_summary.png' and 'rolling_autocall_index_levels.csv'.")
    plt.show()


if __name__ == "__main__":
    main()