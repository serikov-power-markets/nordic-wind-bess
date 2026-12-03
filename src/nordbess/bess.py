"""Daily model of a battery that trades day-ahead and sells the Nordic FCR products.

Decisions per hour t of one day:
  c, d       day-ahead charge and discharge (MW)
  n          FCR-N capacity, symmetric (MW)
  up, dn     FCR-D upwards and downwards capacity (MW)
  soc        state of charge at the end of the hour (MWh)

Reservation rules for limited energy reservoirs (Nordic FCR technical requirements of 14 May 2025,
Table 10):
  power, upwards      d - c + 1.34 n + up + 0.20 dn <= P
  power, downwards    c - d + 1.34 n + 0.20 up + dn <= P
  energy, upwards     soc >= 1 h * n + 1/3 h * up
  energy, downwards   E - soc >= 1 h * n + 1/3 h * dn
The energy rules are applied to the state of charge at the start and at the end of every hour. The day
starts and ends half full.

Revenue: day-ahead price * (d - c) + capacity price * capacity - degradation per MWh discharged.
FCR-N activation is settled after the decision (see `settle`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

PRODUCTS = ("fcrn", "fcrd_up", "fcrd_dn")


@dataclass(frozen=True)
class Battery:
    power: float = 1.0        # MW
    energy: float = 2.0       # MWh
    rte: float = 0.88         # round-trip efficiency
    deg_cost: float = 10.0    # EUR per MWh discharged
    soc0_frac: float = 0.5
    p_n: float = 1.34         # power reserved per MW of FCR-N
    p_opp: float = 0.20       # power reserved in the opposite direction per MW of FCR-D
    e_n: float = 1.0          # hours of energy per MW of FCR-N, each direction
    e_d: float = 1.0 / 3.0    # hours of energy per MW of FCR-D

    @property
    def eta(self) -> float:
        return float(np.sqrt(self.rte))


def solve_day(bat: Battery, da: np.ndarray, cap: dict[str, np.ndarray] | None = None,
              products: tuple[str, ...] = PRODUCTS, trade: bool = True) -> dict:
    """Optimal schedule and reserves for one day at the given prices."""
    T = len(da)
    P, E, eta = bat.power, bat.energy, bat.eta
    s0 = bat.soc0_frac * E
    C, D, S, N, U, W, B = (np.arange(T) + k * T for k in range(7))
    nv = 7 * T
    lb, ub = np.zeros(nv), np.zeros(nv)
    ub[S] = E
    if trade:
        ub[C] = ub[D] = P
    for name, idx in zip(PRODUCTS, (N, U, W)):
        if cap is not None and name in products:
            ub[idx] = P
    # a binary is needed only where charging and discharging at once could pay (negative prices)
    integrality = np.zeros(nv)
    ub[B] = 1
    neg = da < 0
    integrality[B[neg]] = 1

    data, ri, ci, lo, hi = [], [], [], [], []

    def add(coef: dict, low: float, high: float) -> None:
        r = len(lo)
        for j, v in coef.items():
            ri.append(r), ci.append(j), data.append(v)
        lo.append(low), hi.append(high)

    for t in range(T):
        add({D[t]: 1, C[t]: -1, N[t]: bat.p_n, U[t]: 1, W[t]: bat.p_opp}, -np.inf, P)
        add({C[t]: 1, D[t]: -1, N[t]: bat.p_n, U[t]: bat.p_opp, W[t]: 1}, -np.inf, P)
        if neg[t]:
            add({C[t]: 1, B[t]: -P}, -np.inf, 0)
            add({D[t]: 1, B[t]: P}, -np.inf, P)
        prev = {S[t - 1]: -1} if t else {}
        start = 0 if t else s0
        add({S[t]: 1, **prev, C[t]: -eta, D[t]: 1 / eta}, start, start)
        for node in ([S[t - 1]] if t else [None]) + [S[t]]:
            level = {} if node is None else {node: 1}
            const = s0 if node is None else 0.0
            add({**level, N[t]: -bat.e_n, U[t]: -bat.e_d}, -const, np.inf)
            add({**level, N[t]: bat.e_n, W[t]: bat.e_d}, -np.inf, E - const)
    add({S[T - 1]: 1}, s0, s0)

    obj = np.zeros(nv)
    obj[D] = -(da - bat.deg_cost)
    obj[C] = da
    if cap is not None:
        for name, idx in zip(PRODUCTS, (N, U, W)):
            obj[idx] = -np.nan_to_num(cap[name])
    A = csr_matrix((data, (ri, ci)), shape=(len(lo), nv))
    res = milp(obj, constraints=LinearConstraint(A, lo, hi), integrality=integrality, bounds=Bounds(lb, ub),
               options={"time_limit": 60})
    if res.x is None:
        raise RuntimeError(res.message)
    x = np.where(np.abs(res.x) < 1e-9, 0.0, res.x)
    return {"c": x[C], "d": x[D], "soc": x[S], "fcrn": x[N], "fcrd_up": x[U], "fcrd_dn": x[W]}


def settle(bat: Battery, sol: dict, act: dict[str, np.ndarray]) -> dict:
    """Realised revenue of one day (EUR). `act` holds actual prices `da`, the capacity prices, FCR-N energy
    prices `p_up`, `p_dn` and activated energy per MW `n_up`, `n_dn`.

    FCR-N energy: paid at p_up for energy delivered, charged at p_dn for energy absorbed. The net energy
    that leaves the battery (including losses) is bought back at the day-ahead price of the same hour,
    which stands for the energy management the rules require. FCR-D activation is rare and short and its
    energy is neglected.
    """
    da, n = act["da"], sol["fcrn"]
    up, dn = n * np.nan_to_num(act["n_up"]), n * np.nan_to_num(act["n_dn"])
    out = {
        "da": float(da @ (sol["d"] - sol["c"])),
        **{k: float(np.nan_to_num(act[k]) @ sol[k]) for k in PRODUCTS},
        "fcrn_energy": float(np.nansum(up * act["p_up"] - dn * act["p_dn"])),
        "restore": float(-da @ (up / bat.eta - dn * bat.eta)),
        "degradation": float(-bat.deg_cost * (sol["d"].sum() + up.sum())),
    }
    out["total"] = sum(out.values())
    out["cycles"] = float((sol["d"].sum() + up.sum()) / bat.energy)
    out.update({f"mw_{k}": float(sol[k].mean()) for k in PRODUCTS})
    return out


STRATEGIES = {
    # name: (products, day-ahead trading, uses forecasts)
    "da_pf": ((), True, False),
    "da_fc": ((), True, True),
    "fcrn_only": (("fcrn",), True, True),
    "fcrd_only": (("fcrd_up", "fcrd_dn"), False, True),
    "stack_fc": (PRODUCTS, True, True),
    "stack_pf": (PRODUCTS, True, False),
}


def day_results(bat: Battery, act: dict, fc: dict) -> dict[str, dict]:
    """All strategies for one day. Forecast strategies decide on `fc` and are settled at `act`."""
    out = {}
    for name, (products, trade, forecast) in STRATEGIES.items():
        view = fc if forecast else act
        cap = {k: view[k] for k in PRODUCTS} if products else None
        out[name] = settle(bat, solve_day(bat, view["da"], cap, products, trade), act)
    return out
