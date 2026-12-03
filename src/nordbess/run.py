"""Run one stage of the study, or all of them.

    python -m nordbess.run markets|forecast|imbalance|bess|report|all

Battery results are cached per zone and month in data/cache, so an interrupted run continues where it
stopped.
"""

from __future__ import annotations

import json
import sys

import matplotlib
import numpy as np
import pandas as pd

from . import data, forecast, markets
from .bess import Battery, day_results, settle, solve_day

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = data.ROOT / "results"
FIG = data.ROOT / "figures"
CACHE = data.ROOT / "data" / "cache"
FIRST, END = pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2026-12-01", tz="UTC")
BESS_START, BESS_END = "2024-01-01", "2026-11-30"
SE = ("SE1", "SE2", "SE3", "SE4")
MARKET_TZ = "Europe/Brussels"


def clip(x):
    return x[(x.index >= FIRST) & (x.index < END)]


def save(df: pd.DataFrame, name: str, index: bool = False) -> None:
    RES.mkdir(exist_ok=True)
    df.to_csv(RES / f"{name}.csv", index=index, float_format="%.3f")
    print("saved", name, flush=True)


def stage_markets() -> None:
    prices = {z: clip(data.price(z)) for z in ("FI", *SE, "DE")}
    save(markets.price_table(prices), "day_ahead_prices")
    fi = clip(data.fi_panel())
    zones = {"FI": fi, **{z: clip(data.se_panel(z)) for z in SE}}
    save(markets.imbalance_table(zones), "imbalance_prices")
    save(markets.reserve_table({"FI": fi, "SE": clip(data.mimer_fcr())}), "fcr_prices")
    vol = clip(pd.DataFrame({"fcrn": data.fingrid(316), "fcrd_up": data.fingrid(315), "fcrd_dn": data.fingrid(281)}))
    save(vol.groupby(vol.index.year).mean(), "fcr_volumes_fi_mw", index=True)
    act = clip(data.frequency_activation())
    save(act.groupby(act.index.year).mean(), "fcr_activation_per_mw", index=True)


def stage_forecast() -> None:
    panel = clip(data.fi_panel()).asfreq("1h")
    weather = data.openmeteo().reindex(panel.index)
    if weather.empty or weather.notna().mean().min() < 0.5:
        raise RuntimeError("Open-Meteo data missing: run python scripts/download.py openmeteo")
    table, tests = [], []
    for target in ("wind", "load"):
        fc = forecast.walk_forward(panel, weather, target)
        fc.to_csv(RES / f"forecast_fi_{target}_hourly.csv", float_format="%.1f")
        s = forecast.scores(fc).reset_index()
        s.insert(0, "target", target)
        table.append(s)
        d = fc.dropna(subset=["actual", *forecast.MODELS])
        err = {m: (d[m] - d["actual"]).abs() for m in forecast.MODELS}
        for m in ("corrected", "weather_only", "persistence"):
            tests.append({"target": target, "model": m, "mae_minus_tso": (err[m] - err["tso"]).mean(),
                          "newey_west_t": forecast.newey_west_t(err[m] - err["tso"])})
    save(pd.concat(table), "forecast_scores")
    save(pd.DataFrame(tests), "forecast_tests")


def stage_imbalance() -> None:
    panel = clip(data.fi_panel())
    rows, tests, monthly = [], [], {}
    for target, sign, size in (("wind", 1.0, 100.0), ("load", -1.0, 50.0)):
        fc = pd.read_csv(RES / f"forecast_fi_{target}_hourly.csv", index_col=0, parse_dates=True)
        # scale the national series to a portfolio: wind to `size` MW of installed capacity, load to `size` MW mean
        if target == "wind":
            factor = size / forecast.capacity_proxy(panel["wind"]).reindex(fc.index)
        else:
            factor = pd.Series(size / fc["actual"].mean(), index=fc.index)
        fc = fc.dropna(subset=["actual", *forecast.MODELS])
        common = {}
        for m in forecast.MODELS:
            d = markets.imbalance_cost(sign * fc["actual"] * factor.reindex(fc.index),
                                       sign * fc[m] * factor.reindex(fc.index), panel["da"], panel["imb"])
            s = markets.cost_summary(d)
            s["cost_eur_per_mwh"] = sign * s["cost_eur_per_mwh"]       # positive = a loss for both sides
            s["abs_error_pct_of_energy"] = sign * s["abs_error_pct_of_energy"]
            s["energy_gwh"] = sign * s["energy_gwh"]
            s["cost_keur_per_year"] = d["cost"].sum() / len(d) * 8760 / 1000
            rows.append({"area": "FI", "portfolio": target, "forecast": m, **s})
            common[m] = d["cost"]
            monthly[f"{target}_{m}"] = d["cost"].resample("MS").sum() / 1000
        for m in ("corrected", "weather_only", "persistence"):
            diff = common[m] - common["tso"]
            tests.append({"portfolio": target, "forecast": m, "mean_cost_minus_tso_eur_per_h": diff.mean(),
                          "newey_west_t": forecast.newey_west_t(diff)})
    for z in SE:
        p = clip(data.se_panel(z))
        gens = [c for c in ("wind_onshore", "wind_offshore", "solar") if c in p and f"{c}_fc" in p]
        for label, cols, sign in (("wind_solar", gens, 1.0), ("load", ["load"], -1.0)):
            if not cols:
                continue
            actual = p[cols].sum(axis=1, min_count=len(cols))
            bid = p[[f"{c}_fc" for c in cols]].sum(axis=1, min_count=len(cols))
            d = markets.imbalance_cost(sign * actual, sign * bid, p["da"], p["imb"])
            for year, x in d.groupby(d.index.year):
                s = markets.cost_summary(x)
                rows.append({"area": z, "portfolio": label, "forecast": f"tso_{year}",
                             **{k: (sign * v if k in ("cost_eur_per_mwh", "abs_error_pct_of_energy", "energy_gwh") else v)
                                for k, v in s.items()}})
    save(pd.DataFrame(rows), "imbalance_cost")
    save(pd.DataFrame(tests), "imbalance_cost_tests")
    save(pd.DataFrame(monthly), "imbalance_cost_monthly_keur", index=True)


# ---------------------------------------------------------------- battery
def zone_inputs(zone: str) -> pd.DataFrame:
    act = data.frequency_activation()
    if zone == "FI":
        df = data.fi_panel()[["da", "fcrn", "fcrd_up", "fcrd_dn", "imb"]]
        published_up, published_dn = data.fingrid(421), data.fingrid(420)       # from March 2026 only
    else:
        df = pd.DataFrame({"da": data.price(zone)}).join(data.mimer_fcr())
        df["imb"] = data.se_panel(zone)["imb"]
        published_up = published_dn = pd.Series(dtype=float, index=df.index[:0])
    # Fingrid's settlement rule: up-regulation energy at the imbalance price but at least the day-ahead price,
    # down-regulation at most the day-ahead price. Used where no published series exists (assumption for SE).
    df["p_up"] = published_up.reindex(df.index).fillna(np.fmax(df["da"], df["imb"]))
    df["p_dn"] = published_dn.reindex(df.index).fillna(np.fmin(df["da"], df["imb"]))
    return df.join(act[["n_up", "n_dn"]])


def local_days(df: pd.DataFrame) -> dict:
    local = df.index.tz_convert(MARKET_TZ)
    return {d: g for d, g in df.groupby(local.date)}


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Adjust a 23, 24 or 25 hour day to n hours (clock changes)."""
    return x[:n] if len(x) >= n else np.concatenate([x, np.repeat(x[-1], n - len(x))])


def forecast_view(days: dict, day, act: dict) -> dict | None:
    """What is known at the day-ahead gate closure: yesterday's capacity prices and a naive price forecast
    (the day before, or a week before for Monday, Saturday and Sunday)."""
    prev = days.get(day - pd.Timedelta(days=1))
    ref = days.get(day - pd.Timedelta(days=7 if day.weekday() in (0, 5, 6) else 1))
    if prev is None or ref is None:
        return None
    n = len(act["da"])
    fc = {"da": fit_length(ref["da"].to_numpy(float), n)}
    for k in ("fcrn", "fcrd_up", "fcrd_dn"):
        fc[k] = fit_length(prev[k].to_numpy(float), n)
    return None if any(np.isnan(v).any() for v in fc.values()) else fc


def run_days(bat: Battery, days: dict, dates: list) -> pd.DataFrame:
    rows = []
    for day in dates:
        g = days.get(day)
        if g is None or len(g) < 23 or g[["da", "fcrn", "fcrd_up", "fcrd_dn", "n_up"]].isna().any().any():
            continue
        act = {c: g[c].to_numpy(float) for c in g.columns}
        fc = forecast_view(days, day, act)
        if fc is None:
            continue
        res = day_results(bat, act, fc)
        if not g["imb"].isna().any():
            # perfect-foresight arbitrage of the imbalance price, an upper bound only
            sol = solve_day(bat, act["imb"])
            res["imbalance_pf"] = settle(bat, sol, {**act, "da": act["imb"]})
        rows += [{"day": day, "strategy": s, **r} for s, r in res.items()]
    return pd.DataFrame(rows)


def stage_bess() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(BESS_START, BESS_END, freq="D")
    for zone in ("FI", "SE3"):
        days = None
        for month, idx in pd.Series(dates, index=dates).groupby(dates.strftime("%Y-%m")):
            path = CACHE / f"bess_{zone}_{month}.csv"
            if path.exists():
                continue
            if days is None:
                days = local_days(zone_inputs(zone))
            df = run_days(Battery(), days, [t.date() for t in idx])
            tmp = path.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            tmp.replace(path)
            print("bess", zone, month, df["day"].nunique() if len(df) else 0, flush=True)
    # Germany: day-ahead arbitrage only, with the same battery, for comparison
    path = CACHE / "bess_DE.csv"
    if not path.exists():
        bat, rows = Battery(), []
        days = local_days(pd.DataFrame({"da": data.price("DE")}))
        for t in dates:
            g, ref = days.get(t.date()), days.get((t - pd.Timedelta(days=7 if t.weekday() in (0, 5, 6) else 1)).date())
            if g is None or ref is None or len(g) < 23 or g["da"].isna().any() or ref["da"].isna().any():
                continue
            da = g["da"].to_numpy(float)
            for name, view in (("da_pf", da), ("da_fc", fit_length(ref["da"].to_numpy(float), len(da)))):
                sol = solve_day(bat, view)
                value = float(da @ (sol["d"] - sol["c"]) - bat.deg_cost * sol["d"].sum())
                rows.append({"day": t.date(), "strategy": name, "total": value})
        pd.DataFrame(rows).to_csv(path, index=False)
        print("bess DE done", flush=True)
    # sensitivities on every 7th day
    path = CACHE / "bess_sensitivity.csv"
    if not path.exists():
        variants = {"base_2h": Battery(), "1h": Battery(energy=1.0), "4h": Battery(energy=4.0),
                    "deg_30": Battery(deg_cost=30.0), "energy_rule_fcrn_1.5h": Battery(e_n=1.5)}
        out = []
        for zone in ("FI", "SE3"):
            days = None
            for name, bat in variants.items():
                part = CACHE / f"sens_{zone}_{name}.csv"
                if not part.exists():
                    if days is None:
                        days = local_days(zone_inputs(zone))
                    df = run_days(bat, days, [t.date() for t in dates[::7]])
                    g = df[df["strategy"].isin(["stack_fc", "stack_pf"])].groupby("strategy")["total"].mean() * 365 / 1000
                    pd.DataFrame([{"zone": zone, "variant": name, "strategy": k, "keur_per_mw_year": v}
                                  for k, v in g.items()]).to_csv(part, index=False)
                    print("sensitivity", zone, name, flush=True)
                out.append(pd.read_csv(part))
        pd.concat(out).to_csv(path, index=False)


def load_bess(zone: str) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in sorted(CACHE.glob(f"bess_{zone}_*.csv")) if p.stat().st_size > 5])
    df["day"] = pd.to_datetime(df["day"])
    # the FCR-N strategy also trades day-ahead with the power the reservation leaves free
    df["strategy"] = df["strategy"].replace({"fcrn_only": "fcrn_da"})
    return df


ORDER = ["da_fc", "da_pf", "fcrn_da", "fcrd_only", "stack_fc", "stack_pf", "imbalance_pf"]


def stage_report() -> None:
    FIG.mkdir(exist_ok=True)
    annual, monthly = [], {}
    cols = ["da", "fcrn", "fcrd_up", "fcrd_dn", "fcrn_energy", "restore", "degradation", "total"]
    for zone in ("FI", "SE3"):
        df = load_bess(zone)
        for label, sel in [("all", df), *[(str(y), g) for y, g in df.groupby(df["day"].dt.year)]]:
            g = sel.groupby("strategy")
            t = g[cols].mean() * 365 / 1000
            t["cycles_per_day"] = g["cycles"].mean()
            for k in ("mw_fcrn", "mw_fcrd_up", "mw_fcrd_dn"):
                t[k] = g[k].mean()
            t["days"] = g.size()
            t = t.reindex([s for s in ORDER if s in t.index]).reset_index()
            t.insert(0, "period", label)
            t.insert(0, "zone", zone)
            annual.append(t)
        m = df.pivot_table(index=df["day"].dt.to_period("M"), columns="strategy", values="total", aggfunc="mean")
        monthly[zone] = m * 365 / 12 / 1000
        monthly[zone].to_csv(RES / f"bess_monthly_{zone}.csv", float_format="%.3f")
    annual = pd.concat(annual)
    save(annual, "bess_annual")
    # the period of the German study de-battery-multimarket, for a like-for-like comparison
    same = []
    for zone in ("FI", "SE3", "DE"):
        df = load_bess(zone) if zone != "DE" else pd.read_csv(CACHE / "bess_DE.csv", parse_dates=["day"])
        sel = df[(df["day"] >= "2025-01-01") & (df["day"] <= "2026-09-30")]
        g = sel.groupby("strategy")["total"].mean() * 365 / 1000
        same += [{"zone": zone, "strategy": k, "keur_per_mw_year": v, "days": sel["day"].nunique()} for k, v in g.items()]
    save(pd.DataFrame(same), "bess_2025_01_to_2026_09")
    de = pd.read_csv(CACHE / "bess_DE.csv", parse_dates=["day"])
    t = de.pivot_table(index=de["day"].dt.year, columns="strategy", values="total", aggfunc="mean") * 365 / 1000
    save(t.rename_axis("year"), "bess_de_day_ahead", index=True)
    save(pd.read_csv(CACHE / "bess_sensitivity.csv"), "bess_sensitivity")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, zone in zip(axes, ("FI", "SE3")):
        for s in ("da_fc", "fcrn_da", "fcrd_only", "stack_fc", "stack_pf"):
            ax.plot(monthly[zone].index.to_timestamp(), monthly[zone][s], label=s)
        ax.set_title(zone)
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("thousand EUR per MW and month")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "bess_monthly_revenue.png", dpi=150)

    fcr = pd.concat({"FI": clip(data.fi_panel())[["fcrn", "fcrd_up", "fcrd_dn"]], "SE": clip(data.mimer_fcr())}, axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, (col, title) in zip(axes, (("fcrn", "FCR-N"), ("fcrd_up", "FCR-D up"), ("fcrd_dn", "FCR-D down"))):
        for area in ("FI", "SE"):
            m = fcr[(area, col)].resample("MS").mean()
            ax.plot(m.index, m, label=area)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("EUR per MW and hour, monthly mean")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "fcr_prices.png", dpi=150)

    scores = pd.read_csv(RES / "forecast_scores.csv")
    cost = pd.read_csv(RES / "imbalance_cost.csv")
    cost = cost[(cost["area"] == "FI") & (cost["portfolio"] == "wind")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    s = scores[scores["target"] == "wind"]
    axes[0].bar(s["model"], s["mae_mw"])
    axes[0].set_title("Finnish wind, day-ahead MAE (MW)")
    axes[1].bar(cost["forecast"], cost["cost_eur_per_mwh"])
    axes[1].set_title("Imbalance cost of the bid (EUR/MWh)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIG / "wind_forecast_and_cost.png", dpi=150)

    summary = {"bess_all": annual[annual["period"] == "all"].round(2).to_dict(orient="records")}
    (RES / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


STAGES = {"markets": stage_markets, "forecast": stage_forecast, "imbalance": stage_imbalance,
          "bess": stage_bess, "report": stage_report}

if __name__ == "__main__":
    wanted = sys.argv[1:] or ["all"]
    for name in (list(STAGES) if wanted == ["all"] else wanted):
        RES.mkdir(exist_ok=True)
        STAGES[name]()
        print("stage", name, "done", flush=True)
