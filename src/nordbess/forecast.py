"""Day-ahead forecasts of Finnish wind generation and consumption, walk-forward.

Information cut-off: the day-ahead gate closes at 12:00 CET on D-1. The Fingrid forecasts are published
at 12:00 Finnish time (11:00 CET) on D-1, the weather values were forecast two days before the valid
time, and measured errors enter only up to 08:00 UTC on D-1 (or the same hour of D-2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

TARGETS = {"wind": "wind_fc", "load": "load_fc"}
MODELS = ["persistence", "weather_only", "tso", "corrected"]


def capacity_proxy(y: pd.Series, days: int = 90) -> pd.Series:
    """Rolling maximum of measured output up to two days earlier, a stand-in for installed capacity."""
    return y.rolling(24 * days, min_periods=24 * 20).max().shift(48)


def features(panel: pd.DataFrame, weather: pd.DataFrame, target: str, scale: pd.Series) -> pd.DataFrame:
    y, tso = panel[target], panel[TARGETS[target]]
    err = (y - tso) / scale
    # errors known on D-1: mean of the 24 hours ending with the hour 07:00-08:00 UTC of D-1
    recent = err.rolling(24, min_periods=12).mean()
    cut = recent[recent.index.hour == 7]
    cut.index = cut.index.normalize() + pd.Timedelta(days=1)
    day = panel.index.normalize()
    X = pd.DataFrame(index=panel.index)
    X["tso"] = tso / scale
    X["tso_day_mean"] = X["tso"].groupby(day).transform("mean")
    X["tso_ramp"] = X["tso"].diff()
    X["err_d2"] = err.shift(48)
    X["err_recent"] = cut.reindex(day).to_numpy()
    X["hour"] = panel.index.hour
    X["doy"] = panel.index.dayofyear
    X["weekday"] = panel.index.dayofweek
    return X.join(weather)


TSO_FEATURES = ["tso", "tso_day_mean", "tso_ramp", "err_d2", "err_recent"]


def walk_forward(panel: pd.DataFrame, weather: pd.DataFrame, target: str, test_start: str = "2025-01-01",
                 train_start: str = "2024-02-01") -> pd.DataFrame:
    """Out-of-sample forecasts in MW, models refitted at the start of every month on earlier data only."""
    y = panel[target]
    scale = capacity_proxy(y) if target == "wind" else pd.Series(1000.0, index=panel.index)
    X = features(panel, weather, target, scale)
    resid = (y - panel[TARGETS[target]]) / scale
    own_cols = [c for c in X.columns if c not in TSO_FEATURES]
    lag = 48 if target == "wind" else 168
    out = pd.DataFrame({"actual": y, "tso": panel[TARGETS[target]], "persistence": y.shift(lag)})
    out["corrected"] = np.nan
    out["weather_only"] = np.nan
    months = pd.date_range(test_start, panel.index[-1].tz_localize(None), freq="MS", tz="UTC")
    for m in months:
        # data of the last two days before the month are not yet known at the first gate closure
        train = (X.index >= pd.Timestamp(train_start, tz="UTC")) & (X.index < m - pd.Timedelta(days=2))
        test = (X.index >= m) & (X.index < m + pd.offsets.MonthBegin(1))
        for name, cols, goal, base in (("corrected", list(X.columns), resid, panel[TARGETS[target]]),
                                       ("weather_only", own_cols, y / scale, None)):
            ok = train & goal.notna().to_numpy()
            model = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.03, max_iter=500,
                                                  max_leaf_nodes=15, min_samples_leaf=100, random_state=0)
            model.fit(X.loc[ok, cols], goal[ok])
            pred = pd.Series(model.predict(X.loc[test, cols]), index=X.index[test]) * scale[test]
            if base is not None:
                pred = pred + base[test]
            out.loc[test, name] = pred.clip(lower=0)
    return out[out.index >= pd.Timestamp(test_start, tz="UTC")]


def scores(fc: pd.DataFrame) -> pd.DataFrame:
    d = fc.dropna(subset=["actual", *MODELS])
    rows = []
    for m in MODELS:
        e = d[m] - d["actual"]
        rows.append({"model": m, "mae_mw": e.abs().mean(), "rmse_mw": np.sqrt((e ** 2).mean()), "bias_mw": e.mean(),
                     "mae_pct_of_mean": 100 * e.abs().mean() / d["actual"].mean(), "hours": len(d)})
    return pd.DataFrame(rows).set_index("model")


def newey_west_t(diff: pd.Series, lags: int = 7) -> float:
    """t statistic of the mean of the daily means of `diff` with a Newey-West variance."""
    d = diff.dropna().resample("1D").mean().dropna().to_numpy()
    u = d - d.mean()
    var = u @ u / len(u)
    for lag in range(1, lags + 1):
        var += 2 * (1 - lag / (lags + 1)) * (u[lag:] @ u[:-lag]) / len(u)
    return float(d.mean() / np.sqrt(var / len(d)))
