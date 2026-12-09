# Dutch power price forecast and battery dispatch

Does a better price forecast earn a battery more money? Three forecasts of tomorrow's Dutch electricity prices each plan a battery, and every plan is paid at the real prices.

| <!--capture_gbm-->93%<!--/--> | <!--per_year_gbm-->EUR 78,701<!--/--> | <!--lead_over_naive-->EUR 5,165<!--/--> | <!--live_since-->not yet<!--/--> |
| :---: | :---: | :---: | :---: |
| of the perfect profit, planned from my forecast | profit a year, 1 MW and 2 MWh battery | a year more than planning from last week's prices | first live forecast |

![Running total of profit for the four players](reports/writeup_profit.png)

- **What was built.** A forecast of tomorrow's Dutch electricity prices, made each morning from weather, demand and past prices, and a planner that uses it to decide when a battery should buy and sell.
- **What was found.** Planned from my forecast, the battery kept <!--capture_gbm-->93%<!--/--> of the profit that perfect foresight would have made. The textbook method kept <!--capture_lear-->93%<!--/--> and same-as-last-week kept <!--capture_naive-->86%<!--/-->.
- **Next steps.** Use fresher weather forecasts. Mine are 48 hours old, and on the practice period the largest single gain came from adding <!--best_clue-->the weather forecast<!--/-->, which cut the error by <!--best_clue_gain-->35%<!--/-->.

[One-page summary](SUMMARY.md) · [Live record](live/) · [Figures](reports/writeup_facts.md)

## Results

<!-- scoreboard:start -->
| Who plans the battery | Forecast error (naive = 100%) | Cheapest and dearest hours found | Profit a year | Share of the perfect profit |
| --- | --- | --- | --- | --- |
| Perfect foresight | 0% | 100% | EUR&nbsp;85,038 | ██████████&nbsp;100% |
| **This model (gbm)** | **48%** | **78%** | **EUR&nbsp;78,701** | **█████████&nbsp;93%** |
| Textbook method (lear) | 51% | 76% | EUR&nbsp;79,066 | █████████&nbsp;93% |
| Same as last week (naive) | 100% | 69% | EUR&nbsp;73,536 | █████████&nbsp;86% |

688 test days, 1 January 2025 to 19 November 2026. Days skipped for missing data: 0. Every plan was made the day before and paid at the real price. Average error in EUR per MWh: gbm 17.15, lear 18.27, naive 35.50.
<!-- scoreboard:end -->

### What the battery's size and costs do to the result

Each row changes one thing from its low to its high value. The figure is the change in profit a year for a 1 MW battery, averaged over every combination of the other four. All 32 combinations were played over every test day.

<!-- factors:start -->
| What changes | Profit a year changes by | 90% interval |
| --- | --- | --- |
| From 1 to 4 hours of storage | +EUR&nbsp;73,723 | +EUR&nbsp;66,699 to +EUR&nbsp;80,959 |
| From EUR 0 to EUR 20 of wear per MWh moved | -EUR&nbsp;39,709 | -EUR&nbsp;40,844 to -EUR&nbsp;38,484 |
| From 80% to 92% efficiency | +EUR&nbsp;14,477 | +EUR&nbsp;13,472 to +EUR&nbsp;15,533 |
| From the same-as-last-week forecast to my model | +EUR&nbsp;7,012 | +EUR&nbsp;6,005 to +EUR&nbsp;8,376 |
| From 1 to 2 fills a day | +EUR&nbsp;5,177 | +EUR&nbsp;4,310 to +EUR&nbsp;5,980 |
<!-- factors:end -->

Going from the same-as-last-week forecast to mine is worth <!--effect_forecast-->EUR 7,012<!--/--> a year on average across those batteries (90% interval <!--effect_low_forecast-->EUR 6,005<!--/--> to <!--effect_high_forecast-->EUR 8,376<!--/-->).

### Live record

[![Daily forecast](https://github.com/YOUR-GITHUB-NAME/nl-power-battery/actions/workflows/daily-forecast.yml/badge.svg)](https://github.com/YOUR-GITHUB-NAME/nl-power-battery/actions/workflows/daily-forecast.yml)

<!-- live:start -->
The live record starts once the first live forecast has been scored.
<!-- live:end -->

Every file in [`live/`](live/) was committed by the scheduled job before the auction closed. The commit history shows when each one arrived.

## Method

```mermaid
flowchart LR
    data["Prices, weather, load"] --> clues["Clues known the day before"]
    clues --> forecasts["Three forecasts"]
    forecasts --> plans["A battery plan for each"]
    plans --> paid["Paid at the real prices"]
    paid --> whatif["What-if: 32 batteries"]
    forecasts --> live["Live forecast every morning"]
```

- **Data.** Day-ahead prices and the grid operators' load forecasts come from the ENTSO-E Transparency Platform. Weather forecasts come from Open-Meteo's archive of past forecasts, for six points in the Netherlands and Germany. Everything is hourly and starts in early 2024.
- **Clues known the day before.** A forecast for a delivery day uses only what had been published by 11:00 Amsterdam time on the day before. Every build of the feature table rebuilds 20 days from cut-down data and stops if a single value differs.
- **Three forecasts.** `naive` repeats the price of the same hour a week earlier. `lear` is the LEAR model of Lago et al. (2021), a published benchmark, run with the authors' library. `gbm` is my model: gradient-boosted trees (LightGBM) on 30 clues, fitted afresh for every delivery day on at most the 364 days before it. Its settings were chosen on 1 September to 31 December 2024, stored in `config/model.json` and tagged `model-frozen`. The test period starts on <!--first_day-->1 January 2025<!--/--> and was not used to choose anything.
- **A battery plan for each.** The battery is 1 MW and 2 MWh, keeps 94% of the energy each way, fills once a day, and is empty at the start and end of every day. A solver finds the most profitable plan for each forecast.
- **Paid at the real prices.** A plan is fixed the day before and paid at the prices that actually cleared. Perfect foresight plans from those real prices, so it is the most any plan could earn.
- **What-if.** Every combination of two levels of storage duration, efficiency, wear cost, fills a day and forecast, 32 in all, played over every test day. Intervals come from drawing whole weeks again.
- **Live.** A scheduled job on GitHub forecasts the next day every morning before the auction closes at 12:00, and commits the result to `live/`. A day's file is written once and never changed.

## Limits

| Limit | What it could change |
| --- | --- |
| **One market.** Only the day-ahead market is traded. | Real batteries also earn in the intraday and balancing markets. Total earnings are understated, and what a forecast is worth there is not measured. |
| **A small battery in a simple world.** It is assumed too small to move prices, and it pays no grid fees or taxes. | Every euro figure is before fees. A fee charged per MWh would act like the wear cost in the what-if table. |
| **Assumed battery numbers.** Efficiency, wear and fills a day are assumptions. | The what-if table shows how far each one moves the profit. |
| **Each day stands alone.** Nothing is stored overnight. | A plan that carried energy from one day into the next could earn more. All four players lose that option alike. |
| **Old weather.** The weather clues are forecasts made 48 hours ahead. | A trader would use fresher ones, so my model works with a handicap that a real desk would not have. |
| **A short history.** The data starts in February 2024, and the textbook method has its full year of history only from 17 February 2025. | In the first weeks of the test the textbook method learns from less history than it was designed for. |
| **Dropped days.** A day with a gap in any input is left out. | Every total leaves out <!--skipped_days-->0<!--/--> days between the first and the last test day. |

<details>
<summary><strong>Run it yourself</strong></summary>

```bash
python -m pytest          # 116 tests: no internet, key or database needed
python -m src.pipeline    # every stage in order, from fresh prices to this page
```

The pipeline needs Python 3.12, a Postgres database and a free ENTSO-E key in `.env`. The libraries are in `requirements.txt`.

</details>

<details>
<summary><strong>Conventions</strong></summary>

- Every number on this page is written by `python -m src.report.writeup`: whole tables between marker lines, and single figures inside sentences. To change a number, run the command again.

PASTE THE CONVENTION LINES YOU HAVE KEPT SINCE STEP 0 HERE

</details>