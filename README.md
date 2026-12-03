# nordic-wind-bess

Wind forecasts, imbalance cost and a battery on the day-ahead and frequency containment reserve (FCR)
markets of Finland and Sweden, on public data from January 2023 to November 2026, compared with
Germany. A research study with a price-taking, stylised portfolio and battery; it is not a trading
system or a business case.

## Battery: 1 MW / 2 MWh, January 2024 to November 2026

Revenue after degradation, thousand EUR per MW and year (1056 days per zone).

| Strategy | FI all | FI 2024 | FI 2025 | FI 2026 | SE3 all | SE3 2024 | SE3 2025 | SE3 2026 |
|---|---|---|---|---|---|---|---|---|
| Day-ahead, naive forecast | 18 | 18 | 21 | 15 | 26 | 13 | 31 | 33 |
| Day-ahead, perfect foresight | 45 | 47 | 49 | 37 | 40 | 25 | 45 | 49 |
| FCR-N plus day-ahead, forecasts | 175 | 307 | 138 | 73 | 218 | 310 | 194 | 144 |
| FCR-D up and down only, forecasts | 162 | 262 | 164 | 51 | 143 | 283 | 85 | 56 |
| All FCR products plus day-ahead, forecasts | 186 | 318 | 161 | 72 | 228 | 355 | 186 | 138 |
| All, perfect foresight | 261 | 436 | 235 | 99 | 265 | 400 | 219 | 170 |

- **Reserve revenue fell fast.** With forecasts, the stacked battery earned 318 in 2024 and 72 in 2026
  (January to November) in Finland, 355 and 138 in SE3. Mean Finnish hourly-market prices fell from
  45.8 to 9.6 EUR/MW/h (FCR-N), 17.3 to 4.1 (FCR-D up) and 16.6 to 2.9 (FCR-D down) between 2024 and
  2026, while mean procured volumes in that market rose (FCR-D down 55 to 181 MW).
- **Stacking does not always pay with forecasts.** In Finland in 2026 and in SE3 in 2025 and 2026 it
  earned less than FCR-N with day-ahead alone.
- **Forecasts matter.** The naive day-ahead forecast keeps 41% (FI) and 64% (SE3) of the
  perfect-foresight arbitrage revenue.
- **Germany for comparison** (January 2025 to September 2026, same battery): day-ahead arbitrage
  with perfect foresight 81 in Germany, 44 in FI, 46 in SE3. The German 2025 value (72.3) equals the
  independent model of
  [de-battery-multimarket](https://github.com/serikov-power-markets/de-battery-multimarket), which
  reports about 263 for German aFRR capacity over the same period. Over those months the Nordic stack
  with forecasts gives 122 (FI) and 167 (SE3). Products, reservation rules and models differ, so the
  reserve figures show orders of magnitude only.
- **Imbalance price arbitrage** with perfect foresight (195 FI, 139 SE3) is a hindsight figure, not
  an achievable strategy.

Sensitivities (every 7th day, stacked with forecasts, FI / SE3): 2 h base 196 / 220; 1 h 170 / 171;
4 h 198 / 222; degradation 30 EUR/MWh 184 / 208; FCR-N energy requirement 1.5 h 189 / 205.

![Monthly revenue](figures/bess_monthly_revenue.png)
![FCR prices](figures/fcr_prices.png)

## Day-ahead forecasts for Finland, January 2025 to November 2026

| Model | Wind MAE (MW) | Load MAE (MW) |
|---|---|---|
| Persistence (wind: two days before; load: one week before) | 1687 | 616 |
| Gradient boosting on weather and calendar only | 630 | 563 |
| Fingrid day-ahead forecast | 431 | 292 |
| Fingrid forecast plus gradient boosting correction | 390 | 260 |

The correction lowers the MAE of the Fingrid forecast by 9% (wind) and 11% (load); Newey-West t of
the daily loss differences -5.2 and -5.8. The weather-only model is clearly worse than the TSO.

## Imbalance cost

Single-price settlement; cost against selling the measured volume day-ahead. The Finnish wind
portfolio is the national series scaled so that its recent peak output is 100 MW (about 320 GWh a
year); the load portfolio has a mean of 50 MW.

| Wind bid | MAE as share of energy | Imbalance cost (EUR/MWh) |
|---|---|---|
| Persistence | 68% | 3.20 |
| Weather-only model | 25% | 4.76 |
| Fingrid forecast | 17% | 4.58 |
| Corrected forecast | 16% | 4.77 |

**A more accurate forecast did not lower the imbalance cost.** The cost depends on the sign of the
error together with the sign of the imbalance spread, not on the error alone. The cost difference
between the corrected and the Fingrid forecast is not significant (t 1.1), and neither is the lower
cost of persistence (t -0.7), whose volume errors are four times larger. Load: cost close to zero for
all models. In SE3 the TSO forecasts of wind plus solar cost 0.2 to 1.5 EUR/MWh depending on the year, 2023 to 2026.
Under a single price the cost of two positions is additive, so netting them lowers volume, not cost.

![Forecast error and cost](figures/wind_forecast_and_cost.png)

## Model

One linear program per day (mixed-integer where prices are negative), SciPy and HiGHS. Decisions per
hour: day-ahead charge and discharge, FCR-N, FCR-D up and FCR-D down capacity. Reservation rules for
limited energy reservoirs follow Table 10 of the
[Nordic FCR technical requirements](https://www.fingrid.fi/globalassets/dokumentit/fi/sahkomarkkinat/reservit/technical-requirements-for-frequency-containment-reserve-provision-in-the-nordic-synchronous-area_14.5.2025.pdf)
(14 May 2025): power 1.34 MW per MW of FCR-N; 0.2 MW in the opposite direction per MW of FCR-D;
energy 1 h per MW of FCR-N in both directions and 1/3 h per MW of FCR-D. Round-trip efficiency 88%,
degradation 10 EUR per MWh discharged, every day starts and ends half full.

Forecast strategies decide on what is known at the day-ahead gate closure: the capacity prices of the
day before and a naive price forecast (the day before, or a week before for Monday, Saturday and
Sunday). Reserve quantities are fixed at that point and paid at the actual prices.

FCR-N activation is computed from measured grid frequency. Its energy is paid at the FCR-N energy
prices (published by Fingrid from March 2026; before that, and for Sweden, the rule "up at least,
down at most the day-ahead price" applied to the imbalance price). On the published Finnish data the
rule is within 1 EUR in 76% of hours.

Information cut-off of the forecasting models: Fingrid forecasts are published at 12:00 Finnish time
on D-1, weather values were forecast two days before the valid time (ICON, Open-Meteo previous runs,
ten points), measured errors enter only up to the morning of D-1; models are refitted monthly.

## Limitations

- Price-taker: every offered MW is accepted at the published price. The reserve markets are small, so
  more batteries lower prices; the revenue figures are not a forecast.
- The net FCR-N energy is bought back at the day-ahead price in the same hour. It is 0.09 MWh per MW
  and hour in the median and 0.53 at the 99th percentile, so in some hours the real energy management
  (0.34 MW per MW) would have to spread it over time. State of charge within the hour, alert-state
  management, prequalification and FCR-D activation energy are not modelled.
- Swedish FCR prices are the weighted prices published in Mimer. No yearly FCR market, no aFRR, mFRR,
  intraday market, grid fees, taxes or investment cost. Hourly resolution.
- Finnish solar and battery netting of the portfolio's imbalance are not modelled. Wind output
  includes curtailment, which the forecasts do not separate.

## Reproduce

```bash
pip install -e ".[test]"
python scripts/download.py     # needs free Fingrid and ENTSO-E keys; about an hour
python scripts/run_all.py      # restarts a stage after running out of memory; battery months are cached
pytest -q                      # offline tests on synthetic data
```

## Data

Fingrid Open Data (data.fingrid.fi, CC BY 4.0), ENTSO-E Transparency Platform, Svenska kraftnät
Mimer, Open-Meteo (CC BY 4.0). Raw data are not committed.
