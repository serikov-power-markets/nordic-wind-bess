"""Download the inputs that are not committed: Fingrid, ENTSO-E, Svenska kraftnat Mimer, Open-Meteo.

Keys: Fingrid in FINGRID_API_KEY or ~/.fingrid_token, ENTSO-E in ENTSOE_API_KEY or ~/.entsoe_token.
Every file is cached; a second run only fetches what is missing. Total size below 0.3 GB.

    python scripts/download.py
"""

from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
START, END = "2023-01-01", "2026-12-01"        # months [START, END)

FINGRID = {
    75: "wind_generation_15min", 124: "consumption_15min", 165: "consumption_forecast_daily",
    246: "wind_forecast_daily", 247: "solar_forecast_daily", 319: "imbalance_price_15min",
    244: "mfrr_up_regulating_price", 106: "mfrr_down_regulating_price",
    317: "fcrn_hourly_price", 318: "fcrd_up_hourly_price", 283: "fcrd_down_hourly_price",
    316: "fcrn_hourly_volume", 315: "fcrd_up_procured_volume", 281: "fcrd_down_procured_volume",
    177: "frequency_3min", 420: "fcrn_energy_price_down", 421: "fcrn_energy_price_up",
}

ZONES = {"FI": "10YFI-1--------U", "SE1": "10Y1001A1001A44P", "SE2": "10Y1001A1001A45N",
         "SE3": "10Y1001A1001A46L", "SE4": "10Y1001A1001A47J", "DE": "10Y1001A1001A82H"}

MIMER = {"fcr": "PrimaryRegulation"}

# wind regions in Finland (approximate centres of the main turbine clusters; equal weights)
POINTS = [(65.0, 25.5), (64.3, 24.0), (63.6, 22.6), (62.4, 21.6), (61.5, 21.8), (64.5, 26.8),
          (66.0, 27.5), (63.8, 27.8), (60.6, 27.0), (65.8, 24.7)]


def secret(env: str, name: str) -> str:
    return os.environ.get(env) or (Path.home() / name).read_text(encoding="utf-8").strip()


def get(url: str, retries: int = 8, **kw) -> requests.Response:
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=180, **kw)
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code in (429, 502, 503, 504):
            time.sleep(8 * (attempt + 1))
            continue
        return r
    raise RuntimeError(f"request failed after {retries} tries: {url.split('?')[0]}")


def window(ds: int, key: str, a: pd.Timestamp, b: pd.Timestamp) -> pd.DataFrame:
    frames, page = [], 1
    while True:
        r = get(f"https://data.fingrid.fi/api/datasets/{ds}/data", headers={"x-api-key": key},
                params={"startTime": f"{a:%Y-%m-%dT%H}:00:00Z", "endTime": f"{b:%Y-%m-%dT%H}:00:00Z",
                        "pageSize": 20000, "page": page, "sortOrder": "asc"})
        r.raise_for_status()
        js = r.json()
        frames.append(pd.DataFrame(js["data"]))
        time.sleep(6.5)
        if page >= js.get("pagination", {}).get("lastPage", page):
            return pd.concat(frames, ignore_index=True)
        page += 1


def fingrid() -> None:
    out = RAW / "fingrid"
    out.mkdir(parents=True, exist_ok=True)
    key = secret("FINGRID_API_KEY", ".fingrid_token")
    for ds, name in FINGRID.items():
        path = out / f"{ds:03d}_{name}.csv"
        if path.exists():
            continue
        # the API returns at most 40 000 rows per query, so a window that reaches the limit is split
        windows = [(a, min(a + pd.offsets.QuarterBegin(startingMonth=1), pd.Timestamp(END)))
                   for a in pd.date_range(START, END, freq="QS", inclusive="left")]
        if ds == 177:                                            # frequency: much denser than other series
            edges = list(pd.date_range(START, END, freq="7D", inclusive="left")) + [pd.Timestamp(END)]
            windows = list(zip(edges[:-1], edges[1:]))
        frames = []
        while windows:
            a, b = windows.pop(0)
            rows = window(ds, key, a, b)
            if len(rows) >= 40000:
                mid = (a + (b - a) / 2).floor("h")
                windows = [(a, mid), (mid, b)] + windows
                continue
            frames.append(rows)
        df = pd.concat(frames, ignore_index=True)[["startTime", "endTime", "value"]]
        df = df.drop_duplicates("startTime").sort_values("startTime")
        df.to_csv(path, index=False)
        print("fingrid", ds, name, len(df), flush=True)


def entsoe_one(name: str, params: dict) -> None:
    out = RAW / "entsoe" / name
    out.mkdir(parents=True, exist_ok=True)
    for m in pd.date_range(START, END, freq="YS", inclusive="left"):
        path = out / f"{m:%Y}.xml"
        if path.exists():
            continue
        nxt = min(m + pd.offsets.YearBegin(1), pd.Timestamp(END))
        t0 = time.time()
        r = get("https://web-api.tp.entsoe.eu/api",
                params={**params, "securityToken": secret("ENTSOE_API_KEY", ".entsoe_token"),
                        "periodStart": f"{m:%Y%m%d}0000", "periodEnd": f"{nxt:%Y%m%d}0000"})
        if r.status_code != 200 and b"No matching data" not in r.content:
            print("entsoe", name, f"{m:%Y}", "HTTP", r.status_code, flush=True)
            continue
        body = r.content
        if body[:2] == b"PK":                                     # zipped documents (imbalance prices)
            with zipfile.ZipFile(io.BytesIO(body)) as z:
                for i, member in enumerate(z.namelist()):
                    (out / f"{m:%Y}_{i}.part.xml").write_bytes(z.read(member))
            body = b"<zipped/>"
        path.write_bytes(body)
        print("entsoe", name, f"{m:%Y}", len(body), f"{time.time() - t0:.0f}s", flush=True)
        time.sleep(0.3)
    print("entsoe", name, "done", flush=True)


def entsoe() -> None:
    for z, code in ZONES.items():
        entsoe_one(f"price_{z}", {"documentType": "A44", "in_Domain": code, "out_Domain": code})
    for z in ("SE1", "SE2", "SE3", "SE4"):
        code = ZONES[z]
        entsoe_one(f"gen_{z}", {"documentType": "A75", "processType": "A16", "in_Domain": code})
        entsoe_one(f"resfc_{z}", {"documentType": "A69", "processType": "A01", "in_Domain": code})
        entsoe_one(f"load_{z}", {"documentType": "A65", "processType": "A16", "outBiddingZone_Domain": code})
        entsoe_one(f"loadfc_{z}", {"documentType": "A65", "processType": "A01", "outBiddingZone_Domain": code})
        entsoe_one(f"imbalance_{z}", {"documentType": "A85", "controlArea_Domain": code})


def mimer() -> None:
    out = RAW / "mimer"
    out.mkdir(parents=True, exist_ok=True)
    for name, ep in MIMER.items():
        for a in pd.date_range(START, END, freq="QS", inclusive="left"):
            path = out / f"{name}_{a:%Y-%m-%d}.txt"
            if path.exists():
                continue
            b = a + pd.offsets.QuarterBegin(startingMonth=1)
            r = get(f"https://mimer.svk.se/{ep}/DownloadText",
                    params={"periodFrom": f"{a:%m/%d/%Y} 00:00:00", "periodTo": f"{b:%m/%d/%Y} 00:00:00"})
            r.raise_for_status()
            path.write_bytes(r.content)
            print("mimer", path.name, flush=True)


def openmeteo() -> None:
    """Day-ahead weather forecasts for Finnish wind regions (forecast issued two days before valid time,
    so that every value existed before the day-ahead gate closure at 12:00 CET on D-1)."""
    out = RAW / "openmeteo"
    out.mkdir(parents=True, exist_ok=True)
    var = ["wind_speed_80m_previous_day2", "wind_speed_120m_previous_day2", "temperature_2m_previous_day2"]
    for i, (lat, lon) in enumerate(POINTS):
        path = out / f"point{i:02d}.json"
        if path.exists():
            continue
        r = get("https://previous-runs-api.open-meteo.com/v1/forecast",
                params={"latitude": lat, "longitude": lon, "hourly": ",".join(var), "start_date": "2024-02-01",
                        "end_date": "2026-11-30", "models": "icon_seamless", "wind_speed_unit": "ms",
                        "timezone": "UTC"})
        if r.status_code != 200:
            print("openmeteo", i, r.status_code, r.text[:200], flush=True)
            return
        path.write_text(json.dumps(r.json()), encoding="utf-8")
        print("openmeteo", i, flush=True)
        time.sleep(20)


if __name__ == "__main__":
    import sys
    parts = sys.argv[1:] or ["fingrid", "entsoe", "mimer", "openmeteo"]
    for p in parts:
        {"fingrid": fingrid, "entsoe": entsoe, "mimer": mimer, "openmeteo": openmeteo}[p]()
    print("download finished", flush=True)
