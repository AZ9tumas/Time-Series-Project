"""Smoke test: verify all 5 models produce correct outputs."""
import numpy as np
import pandas as pd
from src.models import (
    train_historic_mean, train_seasonal_naive, train_moving_average,
    train_auto_arima, train_sarima, generate_future_forecast,
    detect_seasonal_period,
)

# Build a realistic log-price series (~250 trading days of AAPL-like data)
np.random.seed(42)
n = 250
dates = pd.bdate_range('2024-01-02', periods=n)
log_prices = np.cumsum(np.random.normal(0.0005, 0.015, n)) + np.log(180)
df = pd.DataFrame({'Open': log_prices}, index=dates)

split = int(n * 0.9)  # 225 train, 25 valid
train = df.iloc[:split]
valid = df.iloc[split:]
n_valid = len(valid)

print(f"Train: {len(train)}, Valid: {n_valid}")
print()

# ── Baseline models (3-tuple) ────────────────────────────────────────
for name, fn in [("Historic Mean", train_historic_mean),
                 ("Seasonal Naive", train_seasonal_naive),
                 ("Moving Average", train_moving_average)]:
    preds, rmse, mae = fn(train, valid)
    assert len(preds) == n_valid, f"{name}: len mismatch {len(preds)} != {n_valid}"
    assert rmse > 0, f"{name}: RMSE not positive"
    assert mae > 0, f"{name}: MAE not positive"
    print(f"[OK] {name:16s}  RMSE=${rmse:.4f}  MAE=${mae:.4f}  len={len(preds)}")

# ── Auto ARIMA (3-tuple, walk-forward) ────────────────────────────────
preds_ar, rmse_ar, mae_ar = train_auto_arima(train, valid)
assert len(preds_ar) == n_valid
assert rmse_ar > 0
assert np.std(preds_ar) > 0, "Auto ARIMA predictions are FLAT!"
print(f"[OK] {'Auto ARIMA':16s}  RMSE=${rmse_ar:.4f}  MAE=${mae_ar:.4f}  std={np.std(preds_ar):.6f}")

# ── SARIMA (4-tuple, walk-forward) ────────────────────────────────────
preds_s, rmse_s, mae_s, pinfo = train_sarima(train, valid)
assert len(preds_s) == n_valid
assert rmse_s > 0
assert np.std(preds_s) > 0, "SARIMA predictions are FLAT!"
required_keys = {'p', 'd', 'q', 'P', 'D', 'Q', 'seasonal_period', 'method'}
assert required_keys.issubset(pinfo.keys()), f"Missing keys: {required_keys - pinfo.keys()}"
assert pinfo['D'] == 0, f"D should be 0, got {pinfo['D']}"
print(f"[OK] {'SARIMA':16s}  RMSE=${rmse_s:.4f}  MAE=${mae_s:.4f}  std={np.std(preds_s):.6f}")
print(f"     params: {pinfo}")

# ── Seasonal period detection ─────────────────────────────────────────
s = detect_seasonal_period(log_prices)
print(f"\n[OK] Detected seasonal period: {s}")

# ── Future forecast ───────────────────────────────────────────────────
raw_df = pd.DataFrame({'Open': np.exp(log_prices)}, index=dates)
for mtype in ["Auto ARIMA", "SARIMA", "Historic Mean", "Seasonal Naive", "Moving Average"]:
    fc = generate_future_forecast(raw_df, mtype, 10)
    assert len(fc) == 10, f"Future {mtype}: len {len(fc)} != 10"
    assert (fc > 0).all(), f"Future {mtype}: negative prices"
    print(f"[OK] Future {mtype:16s}  len={len(fc)}  range=[{fc.min():.2f}, {fc.max():.2f}]")

print("\n✅ ALL SMOKE TESTS PASSED")
