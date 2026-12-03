"""Parsers: every series becomes an hourly series or table on a UTC index."""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
RES = {"PT1M": 1, "PT15M": 15, "PT30M": 30, "PT60M": 60}
PSR = {"B16": "solar", "B18": "wind_offshore", "B19": "wind_onshore"}


# ---------------------------------------------------------------- Fingrid
@lru_cache(maxsize=None)
def fingrid_raw(ds: int) -> pd.Series:
    path = next((RAW / "fingrid").glob(f"{ds:03d}_*.csv"))
    df = pd.read_csv(path)
    idx = pd.to_datetime(df["startTime"], utc=True, format="ISO8601")
    return pd.Series(df["value"].to_numpy(float), index=idx).sort_index()


def fingrid(ds: int) -> pd.Series:
    """Hourly mean of a Fingrid series (sub-hourly values are averaged; missing hours stay missing)."""
    return fingrid_raw(ds).resample("1h").mean()


def frequency_activation() -> pd.DataFrame:
    """Per hour and per MW of capacity: mean activated FCR-N energy up and down and FCR-D up and down,
    from 3-minute frequency samples. FCR-N is linear in 49.9-50.1 Hz, FCR-D in 49.9-49.5 and 50.1-50.5 Hz."""
    f = fingrid_raw(177)
    f = f[(f > 49.0) & (f < 51.0)]
    return activation_from_frequency(f)


def activation_from_frequency(f: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({
        "n_up": ((50.0 - f) / 0.1).clip(0, 1),
        "n_dn": ((f - 50.0) / 0.1).clip(0, 1),
        "d_up": ((49.9 - f) / 0.4).clip(0, 1),
        "d_dn": ((f - 50.1) / 0.4).clip(0, 1),
    })
    return df.resample("1h").mean()


# ---------------------------------------------------------------- ENTSO-E
def parse_entsoe(xml: bytes) -> list[tuple]:
    """Rows (timestamp, resolution in minutes, psr type, category, value). Curve type A03 omits points that
    repeat the previous value, so every period is expanded to its full length and forward filled.
    Consumption series of generation documents and non-first auction sequences are skipped."""
    root = ET.fromstring(xml)
    ns = {"n": root.tag.split("}")[0].strip("{")}
    rows: list[tuple] = []
    for ts in root.findall("n:TimeSeries", ns):
        seq = ts.find("n:classificationSequence_AttributeInstanceComponent.position", ns)
        if seq is not None and seq.text != "1":
            continue
        if ts.find("n:outBiddingZone_Domain.mRID", ns) is not None and ts.find("n:inBiddingZone_Domain.mRID", ns) is None \
                and ts.find(".//n:psrType", ns) is not None:
            continue
        psr_el = ts.find(".//n:psrType", ns)
        psr = PSR.get(psr_el.text, psr_el.text) if psr_el is not None else ""
        for p in ts.findall("n:Period", ns):
            start = pd.Timestamp(p.find("n:timeInterval/n:start", ns).text)
            end = pd.Timestamp(p.find("n:timeInterval/n:end", ns).text)
            step = RES[p.find("n:resolution", ns).text]
            n = int((end - start) / pd.Timedelta(minutes=step))
            values: dict[tuple, dict] = {}
            for pt in p.findall("n:Point", ns):
                pos = int(pt.find("n:position", ns).text)
                cat_el = pt.find("n:imbalance_Price.category", ns)
                cat = cat_el.text if cat_el is not None else ""
                for tag in ("price.amount", "imbalance_Price.amount", "quantity"):
                    el = pt.find(f"n:{tag}", ns)
                    if el is not None:
                        values.setdefault((cat,), {})[pos] = float(el.text)
                        break
            for (cat,), v in values.items():
                full = pd.Series(v).reindex(range(1, n + 1)).ffill()
                for pos, val in full.items():
                    rows.append((start + pd.Timedelta(minutes=step * (pos - 1)), step, psr, cat, val))
    return rows


@lru_cache(maxsize=None)
def entsoe(name: str) -> pd.DataFrame:
    """Hourly table with one column per production type (or a single column `value`)."""
    files = sorted((RAW / "entsoe" / name).glob("*.xml"))
    cached = ROOT / "data" / "parsed" / f"{name}.pkl"
    if cached.exists() and files and cached.stat().st_mtime > max(f.stat().st_mtime for f in files):
        return pd.read_pickle(cached)
    rows: list[tuple] = []
    for path in files:
        body = path.read_bytes()
        if body.startswith(b"<zipped/>") or b"Acknowledgement_MarketDocument" in body[:300]:
            continue
        rows += parse_entsoe(body)
    table = hourly_table(rows)
    cached.parent.mkdir(parents=True, exist_ok=True)
    table.to_pickle(cached)
    return table


def hourly_table(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ts", "step", "psr", "cat", "value"])
    if df.empty:
        return pd.DataFrame()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    # where two resolutions cover the same instant, keep the finer one
    df = df.sort_values("step", kind="stable").drop_duplicates(["ts", "psr", "cat"], keep="first")
    df["key"] = np.where(df["psr"] != "", df["psr"], "value")
    wide = df.groupby(["ts", "key"])["value"].mean().unstack()
    return wide.sort_index().resample("1h").mean()


def price(zone: str) -> pd.Series:
    return entsoe(f"price_{zone}")["value"].rename(f"da_{zone}")


# ---------------------------------------------------------------- Svenska kraftnat Mimer (FCR)
def parse_mimer_fcr(text: str) -> pd.DataFrame:
    """Swedish FCR prices (EUR/MW and hour). Timestamps are Swedish local time; the repeated autumn hour
    is written as 02:01."""
    df = pd.read_csv(io.StringIO(text.lstrip("﻿")), sep=";", decimal=",", dtype=str)
    df = df[df["Datum"].str.match(r"\d{4}-\d{2}-\d{2}", na=False)]
    second = df["Datum"].str.slice(14, 16) == "01"
    naive = pd.to_datetime(df["Datum"].str.slice(0, 14) + "00:00")
    local = pd.DatetimeIndex(naive).tz_localize("Europe/Stockholm", ambiguous=(~second).to_numpy(),
                                                nonexistent="NaT")
    cols = {"FCR-N Pris (EUR/MW)": "fcrn", "FCR-D upp Pris (EUR/MW)": "fcrd_up", "FCR-D ned Pris (EUR/MW)": "fcrd_dn"}
    out = pd.DataFrame({v: pd.to_numeric(df[k].str.replace(",", ".", regex=False), errors="coerce").to_numpy()
                        for k, v in cols.items() if k in df.columns}, index=local.tz_convert("UTC"))
    return out[out.index.notna()]


def mimer_fcr() -> pd.DataFrame:
    frames = [parse_mimer_fcr(p.read_text(encoding="utf-8-sig")) for p in sorted((RAW / "mimer").glob("fcr_*.txt"))]
    df = pd.concat(frames)
    return df[~df.index.duplicated()].sort_index().resample("1h").mean()


# ---------------------------------------------------------------- Open-Meteo
def openmeteo() -> pd.DataFrame:
    """Mean over the Finnish wind points of day-ahead wind speed (and its cube) and temperature."""
    parts = []
    for path in sorted((RAW / "openmeteo").glob("point*.json")):
        h = json.loads(path.read_text(encoding="utf-8"))["hourly"]
        df = pd.DataFrame(h).set_index("time")
        df.index = pd.to_datetime(df.index, utc=True)
        df.columns = [c.replace("_previous_day2", "") for c in df.columns]
        parts.append(df.astype(float))
    if not parts:
        return pd.DataFrame()
    cube = pd.concat([p[["wind_speed_80m", "wind_speed_120m"]].clip(upper=13) ** 3 for p in parts])
    mean = pd.concat(parts).groupby(level=0).mean()
    spread = pd.concat(parts)["wind_speed_80m"].groupby(level=0).std()
    cube = cube.groupby(level=0).mean().add_suffix("_cube")
    return mean.join(cube).assign(ws_spread=spread)


# ---------------------------------------------------------------- panels
def fi_panel() -> pd.DataFrame:
    cols = {"wind": fingrid(75), "wind_fc": fingrid(246), "load": fingrid(124), "load_fc": fingrid(165),
            "solar_fc": fingrid(247), "imb": fingrid(319), "fcrn": fingrid(317), "fcrd_up": fingrid(318),
            "fcrd_dn": fingrid(283), "da": price("FI")}
    return pd.DataFrame(cols)


def se_panel(zone: str) -> pd.DataFrame:
    gen, fc = entsoe(f"gen_{zone}"), entsoe(f"resfc_{zone}")
    out = pd.DataFrame({"da": price(zone)})
    for col in ("wind_onshore", "wind_offshore", "solar"):
        if col in gen:
            out[col] = gen[col]
        if col in fc:
            out[f"{col}_fc"] = fc[col]
    out["load"] = entsoe(f"load_{zone}")["value"]
    out["load_fc"] = entsoe(f"loadfc_{zone}")["value"]
    imb = entsoe(f"imbalance_{zone}")
    out["imb"] = imb["value"]
    return out
