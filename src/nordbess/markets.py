"""Descriptive statistics of day-ahead, imbalance and FCR prices, and the cost of forecast errors."""

from __future__ import annotations

import numpy as np
import pandas as pd


def day_spread(p: pd.Series, hours: int = 2) -> pd.Series:
    """Per day, mean of the `hours` dearest minus mean of the `hours` cheapest hours."""
    def spread(x: pd.Series) -> float:
        s = np.sort(x.dropna().to_numpy())
        return s[-hours:].mean() - s[:hours].mean() if len(s) >= 20 else np.nan
    return p.resample("1D").apply(spread)


def price_table(prices: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for zone, p in prices.items():
        p = p.dropna()
        sp = day_spread(p)
        for year, x in p.groupby(p.index.year):
            rows.append({"zone": zone, "year": year, "mean": x.mean(), "std": x.std(),
                         "spread_2h": sp[sp.index.year == year].mean(), "negative_share_pct": 100 * (x < 0).mean(),
                         "hours": len(x)})
    return pd.DataFrame(rows)


def imbalance_table(zones: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for zone, df in zones.items():
        d = (df["imb"] - df["da"]).dropna()
        for year, x in d.groupby(d.index.year):
            rows.append({"zone": zone, "year": year, "mean_imb_minus_da": x.mean(), "median": x.median(),
                         "mean_abs": x.abs().mean(), "p05": x.quantile(0.05), "p95": x.quantile(0.95), "hours": len(x)})
    return pd.DataFrame(rows)


def reserve_table(series: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for area, df in series.items():
        for year, x in df.groupby(df.index.year):
            for product in ("fcrn", "fcrd_up", "fcrd_dn"):
                v = x[product].dropna()
                if len(v):
                    rows.append({"area": area, "year": year, "product": product, "mean": v.mean(),
                                 "median": v.median(), "p95": v.quantile(0.95), "hours": len(v)})
    return pd.DataFrame(rows)


def imbalance_cost(actual: pd.Series, bid: pd.Series, da: pd.Series, imb: pd.Series) -> pd.DataFrame:
    """Single-price settlement: revenue = bid * da + (actual - bid) * imb. The cost against selling the
    measured volume day-ahead is (actual - bid) * (da - imb); positive values are a loss."""
    d = pd.concat({"actual": actual, "bid": bid, "da": da, "imb": imb}, axis=1).dropna()
    d["cost"] = (d["actual"] - d["bid"]) * (d["da"] - d["imb"])
    d["abs_error"] = (d["actual"] - d["bid"]).abs()
    return d


def cost_summary(d: pd.DataFrame) -> dict:
    energy = d["actual"].sum()
    return {"cost_eur_per_mwh": d["cost"].sum() / energy, "abs_error_pct_of_energy": 100 * d["abs_error"].sum() / energy,
            "capture_price": (d["actual"] * d["da"]).sum() / energy, "energy_gwh": energy / 1000, "hours": len(d)}
