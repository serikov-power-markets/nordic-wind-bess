"""Offline tests on synthetic data."""

import numpy as np
import pandas as pd

from nordbess import data, forecast, markets
from nordbess.bess import Battery, day_results, settle, solve_day

BAT = Battery()
RNG = np.random.default_rng(1)


def check_rules(sol, bat=BAT, tol=1e-6):
    c, d, n, u, w, soc = (sol[k] for k in ("c", "d", "fcrn", "fcrd_up", "fcrd_dn", "soc"))
    assert (d - c + 1.34 * n + u + 0.2 * w <= bat.power + tol).all()
    assert (c - d + 1.34 * n + 0.2 * u + w <= bat.power + tol).all()
    start = np.concatenate([[bat.soc0_frac * bat.energy], soc[:-1]])
    for level in (start, soc):
        assert (level >= bat.e_n * n + u / 3 - tol).all()
        assert (bat.energy - level >= bat.e_n * n + w / 3 - tol).all()
    assert abs(soc[-1] - bat.soc0_frac * bat.energy) < tol
    np.testing.assert_allclose(soc - start, bat.eta * c - d / bat.eta, atol=tol)


def test_reservation_rules_hold_for_random_prices():
    for _ in range(5):
        da = RNG.normal(50, 60, 24)
        cap = {k: RNG.uniform(0, 80, 24) for k in ("fcrn", "fcrd_up", "fcrd_dn")}
        check_rules(solve_day(BAT, da, cap))


def test_flat_prices_give_no_trade():
    sol = solve_day(BAT, np.full(24, 50.0))
    assert sol["d"].sum() < 1e-6 and sol["c"].sum() < 1e-6


def test_buys_cheap_sells_dear():
    da = np.full(24, 50.0)
    da[3], da[18] = 0.0, 300.0
    sol = solve_day(BAT, da)
    assert sol["c"][3] > 0.99 and sol["d"][18] > 0.8


def test_negative_prices_no_simultaneous_charge_and_discharge():
    sol = solve_day(BAT, np.full(24, -100.0))
    assert (np.minimum(sol["c"], sol["d"]) < 1e-6).all()


def test_power_limits_of_single_products():
    zero, high = np.zeros(24), np.full(24, 100.0)
    n = solve_day(BAT, np.full(24, 50.0), {"fcrn": high, "fcrd_up": zero, "fcrd_dn": zero}, ("fcrn",), False)
    np.testing.assert_allclose(n["fcrn"], 1 / 1.34, atol=1e-6)
    d = solve_day(BAT, np.full(24, 50.0), {"fcrn": zero, "fcrd_up": high, "fcrd_dn": high}, ("fcrd_up", "fcrd_dn"), False)
    np.testing.assert_allclose(d["fcrd_up"] + d["fcrd_dn"], 2 / 1.2, atol=1e-6)


def actual(T=24):
    da = RNG.normal(60, 40, T)
    return {"da": da, "fcrn": RNG.uniform(0, 50, T), "fcrd_up": RNG.uniform(0, 50, T),
            "fcrd_dn": RNG.uniform(0, 50, T), "p_up": da + 5, "p_dn": da - 5,
            "n_up": np.full(T, 0.1), "n_dn": np.full(T, 0.1)}


def test_perfect_foresight_stacking_beats_forecast_on_capacity_and_arbitrage():
    for _ in range(3):
        act, other = actual(), actual()
        res = day_results(BAT, act, other)
        decision = lambda r: r["da"] + r["fcrn"] + r["fcrd_up"] + r["fcrd_dn"]
        pf = solve_day(BAT, act["da"], {k: act[k] for k in ("fcrn", "fcrd_up", "fcrd_dn")})
        fc = solve_day(BAT, other["da"], {k: other[k] for k in ("fcrn", "fcrd_up", "fcrd_dn")})
        obj = lambda s: decision(settle(BAT, s, act)) - BAT.deg_cost * s["d"].sum()
        assert obj(pf) >= obj(fc) - 1e-6
        assert set(res) == {"da_pf", "da_fc", "fcrn_only", "fcrd_only", "stack_fc", "stack_pf"}


def test_settlement_of_fcrn_energy():
    sol = {k: np.zeros(1) for k in ("c", "d", "fcrn", "fcrd_up", "fcrd_dn")}
    sol["fcrn"] = np.array([0.5])
    act = {"da": np.array([100.0]), "fcrn": np.array([20.0]), "fcrd_up": np.zeros(1), "fcrd_dn": np.zeros(1),
           "p_up": np.array([120.0]), "p_dn": np.array([80.0]), "n_up": np.array([0.2]), "n_dn": np.array([0.1])}
    r = settle(BAT, sol, act)
    assert np.isclose(r["fcrn"], 10.0)
    assert np.isclose(r["fcrn_energy"], 0.1 * 120 - 0.05 * 80)
    assert np.isclose(r["restore"], -100 * (0.1 / BAT.eta - 0.05 * BAT.eta))
    assert np.isclose(r["degradation"], -1.0)


def test_activation_from_frequency():
    idx = pd.date_range("2025-01-01", periods=2, freq="30min", tz="UTC")
    a = data.activation_from_frequency(pd.Series([49.95, 50.2], index=idx)).iloc[0]
    assert np.isclose(a["n_up"], 0.25) and np.isclose(a["n_dn"], 0.5)
    assert np.isclose(a["d_dn"], 0.125) and a["d_up"] == 0


ENTSOE = b"""<?xml version="1.0"?><Publication_MarketDocument xmlns="urn:x">
<TimeSeries><curveType>A03</curveType><Period><timeInterval><start>2025-01-01T00:00Z</start><end>2025-01-01T04:00Z</end></timeInterval>
<resolution>PT60M</resolution><Point><position>1</position><price.amount>10</price.amount></Point>
<Point><position>3</position><price.amount>30</price.amount></Point></Period></TimeSeries></Publication_MarketDocument>"""


def test_entsoe_omitted_points_are_forward_filled():
    table = data.hourly_table(data.parse_entsoe(ENTSOE))
    assert table["value"].tolist() == [10, 10, 30, 30]


def test_mimer_clock_change():
    text = ("Datum;FCR-N Pris (EUR/MW);FCR-D upp Pris (EUR/MW);FCR-D ned Pris (EUR/MW);\n"
            "2025-10-26 02:00:00;1,5;2;3;\n2025-10-26 02:01:00;4;5;6;\nSumma;1;2;3;\n")
    df = data.parse_mimer_fcr(text)
    assert [str(t) for t in df.index] == ["2025-10-26 00:00:00+00:00", "2025-10-26 01:00:00+00:00"]
    assert df["fcrn"].tolist() == [1.5, 4.0]


def test_imbalance_cost_sign():
    idx = pd.date_range("2025-01-01", periods=1, freq="h", tz="UTC")
    s = lambda v: pd.Series([v], index=idx, dtype=float)
    # short of the bid while the imbalance price is above day-ahead: a loss
    d = markets.imbalance_cost(s(8), s(10), s(50), s(90))
    assert d["cost"].iloc[0] == 80


def test_walk_forward_uses_no_future_data():
    idx = pd.date_range("2024-01-01", "2025-02-28 23:00", freq="h", tz="UTC")
    wind = pd.Series(1000 + 500 * np.sin(np.arange(len(idx)) / 30) + RNG.normal(0, 50, len(idx)), index=idx)
    panel = pd.DataFrame({"wind": wind, "wind_fc": wind + RNG.normal(0, 100, len(idx))})
    weather = pd.DataFrame({"ws": wind / 100}, index=idx)
    base = forecast.walk_forward(panel, weather, "wind")
    changed = panel.copy()
    changed.loc["2025-02-10":, "wind"] *= 3
    later = forecast.walk_forward(changed, weather, "wind")
    cut = base.index < pd.Timestamp("2025-02-10", tz="UTC")
    np.testing.assert_allclose(base.loc[cut, "corrected"], later.loc[cut, "corrected"])
