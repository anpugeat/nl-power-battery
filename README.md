# Dutch power forecast: How to make money with your own battery

Did you know that the power grid in the Netherlands sort of operates like a stock market? I only recently found out too. If you have a means of power storage, like a battery, you can tell the grid at what times you intend to buy, or sell electricity. The market for tomorrow, i.e. when you will choose to buy and sell power, closes at midday today. Therefore, in order to make money, we need to be able to predict the highs and lows of energy prices for tomorrow, today!

Let's see if we can make some money with our own hypothetical battery: sell high, and buy low!

## The Results

Our model takes in a multitude of data sources: historical energy prices, what day it is, energy load forecasts, and weather forecasts for wind, sun, and temperature - training itself every day using data from the last 364 days.

After training our model, we gave our model a battery (1 MW and 2 MWh), and simulated its profits from 1 Jan 2025 up until 8 Dec 2026, and our model made, across that time:

| a 92% share                                         | EUR 79,338                                  | EUR 5,177                                                     | 10 Dec 2026         |
| :-------------------------------------------------: | :-----------------------------------------: | :-----------------------------------------------------------: | :-----------------: |
| of the perfect profit (if you came from the future) | profit a year, for a 1 MW and 2 MWh battery | a year more than buying / selling based on last week's prices | first live forecast |

The profits you see above may be true across 1 Jan 2025 to 8 Dec 2026 (time of writing this README), but the model is automated to run daily, and has likely continued publishing figures up until today on my live dashboard.

## The Live Dashboard

I've spent a lot of time creating a beautiful live dashboard in Tableau, and would appreciate a visit. It offers unique visualisations, including about the energy market, the model's weather forecast sources, hypothetical battery conditions (wear, efficiency, fills per day), and much more.

The dashboard is updated daily, with the model's pipeline fully automated using Google sheets and Github actions. [Click me or the picture below to see more!](https://public.tableau.com/app/profile/alexander.pugeat/viz/Dutchpowerforecastandbattery/Overview)

[![Dashboard screenshot](tableau/DASHBOARD.png)](https://public.tableau.com/app/profile/alexander.pugeat/viz/Dutchpowerforecastandbattery/Overview)

## Comparisons: The Textbook model

Here, we compare our model's performance against what is seen as the "textbook" model, the LEAR benchmark (Lago et al., 2021). 

**Last 90 days:** 85 test days, 10 Sep 2026 to 8 Dec 2026, 5 skipped for missing data from ENTSO-E.

| Who plans the battery | Forecast error (naive = 100%) | Cheapest and dearest hours found | Profit a year | Share of the perfect profit |
| --- | --- | --- | --- | --- |
| Perfect foresight | 0% | 100% | EUR 104,686 | ██████████ 100% |
| **My model (gbm)** | **51%** | **72%** | **EUR 93,376** | **█████████ 89%** |
| Textbook method (lear) | 47% | 72% | EUR 92,119 | █████████ 88% |
| Same as last week (naive) | 100% | 65% | EUR 89,748 | █████████ 86% |

**All of 2026:** 337 test days, 1 Jan 2026 to 8 Dec 2026, 5 skipped for missing data from ENTSO-E. 

| Who plans the battery | Forecast error (naive = 100%) | Cheapest and dearest hours found | Profit a year | Share of the perfect profit |
| --- | --- | --- | --- | --- |
| Perfect foresight | 0% | 100% | EUR 97,999 | ██████████ 100% |
| **My model (gbm)** | **52%** | **78%** | **EUR 91,314** | **█████████ 93%** |
| Textbook method (lear) | 53% | 78% | EUR 91,195 | █████████ 93% |
| Same as last week (naive) | 100% | 69% | EUR 85,468 | █████████ 87% |

## Method

A brief overview of how the model works:

1. **Pulls data.** Energy prices and load forecasts come from ENTSO-E, i.e. the public data hub of Europe's grid operators. Weather forecasts come from Open-Meteo, for six spots in and around the Netherlands and Germany. Their APIs are free to use.
2. **Puts on a blindfold.** The market closes at midday, so our model, whether for training or real prices, can only see what was known by 11:00 AM the day before.
3. **Build our model.** We try out a few different configurations: how many decision trees, how big, etc. across a testing period, and keep the best-performing version. If our model was an athlete, this would be akin to picking out our athlete's height and weight based off of an open tryout.
4. **Train our model.** For every day, our model learns from the past 364 days of data, in order to guess the prices of each hour for tomorrow. Building on our athlete analogy, this would be like watching a whole year of match footage of our opponent, so that our athlete is well-prepared for tomorrow's opponent.
5. **Buy low, and sell high.** Based off the price data, we can use an algorithm to pick when to buy and sell power - we assume our battery is 1 MW and 2 MWh, loses 6% of charge when buying and selling, and is filled up once a day.
6. **Tally our profits.** Based on the times we chose to buy and sell, we tally our profits based on the real prices of that day.
7. **Repeat.** The same model runs on GitHub actions every morning, and continues the forecast for tomorrow.

**Technical details:**

The model is a LightGBM regressor: 600 trees, 15 leaves, L1 loss, and a learning rate of 0.05. It's one model for all 24 hours, with 30 features: price lags of 1, 2, 3, and 7 days, calendar flags, load forecasts for NL and DE, and weather forecasts for the six spots. It's refit every day on a rolling 364-day window (walk-forward), and the settings came from a grid of 12 candidates, scored on 1 Sep 2024 to 31 Dec 2024. The battery plan is a small mixed-integer programme, solved with SciPy.

## What's missing?

At the end of the day, this is just a hypothetical, and in the real world there are many other factors to consider in terms of net profit.

**A simplified, digital battery:** We don't consider any fees / maintenance costs for the battery. These could definitely cause expenses to build up over time.

**Leftover energy**: We assume all energy has to be depleted by end of day. Perhaps a better plan sometimes would be to hold energy until the next day to sell.

**Old weather:** We only have the free weather forecasts made 48 hours ahead. More recent forecasts would certainly give us stronger predictions.

**One market only:** With a real battery, you can also likely earn on the intraday and balancing markets. We've only considered the day-before market.

## Fine print

- All timestamps are stored in UTC. Amsterdam time is used only to define the delivery day and the cut-off.
- Everything is hourly. Quarter-hour prices are averaged to hourly.
- The forecast cut-off is 11:00 Amsterdam time on the day before delivery.
- Price data starts 1 January 2024. Weather data starts 18 February 2024, which is as far back as Open-Meteo's forecasts go. Tuning uses 2024 only. The test period starts 1 January 2025.