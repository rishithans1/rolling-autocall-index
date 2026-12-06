# Rolling Phoenix Autocallable Index

A systematic rules-based index engine that rolls **Phoenix Autocallable** vintages on **`SPY`** with monthly observation cadence, memory coupons, knock-out barriers, and European put downside protection.

![Rolling Phoenix Autocallable Summary](project1_rolling_autocall_summary.png)

## Index Rules & Mechanics

- **Rolling Vintage Issuance:** Launches a new 1-year (`252` trading days) autocallable tranche every `21` trading days (up to `12` active tranches).
- **Coupon & Memory:** Pays a `1.50%` periodic coupon when spot is at or above `80%` of initial strike (`coupon_barrier = 0.80`); missed coupons accumulate in memory and are released once the barrier is reclaimed.
- **Autocall Knock-Out:** If spot is at or above `100%` of initial strike on a non-maturity observation date, the tranche redeems early at par (`1.00`) plus any due coupons.
- **Maturity Downside:** At maturity, if spot finishes below the `70%` put strike (`put_strike = 0.70`), principal absorbs geared downside below the strike; otherwise principal is returned at par.
- **Transaction Costs & Excess Return:** Applies `10 bps` turnover cost on issuance/redemption/knock-out events and reports both Total Return (TR) and Excess Return (ER, net of `^IRX`).

## Quickstart

```bash
pip install -r requirements.txt
python rolling_autocall_index.py