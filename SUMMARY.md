# Can a price forecast make a battery pay?

Alexander Pugeat · (month and year) · (link to the repository)

<!-- headline:start -->
**Over 688 days from 2025-01-01 to 2026-11-19, the gbm forecast captured 93% of what a perfect forecast would have earned, which is EUR 5,165 a year more than the naive forecast, for a battery of 1 MW and 2 MWh.**

![Running total of profit for the four players](reports/writeup_profit.png)
<!-- headline:end -->

## The question

(Three or four sentences. Power prices change every hour. A battery earns by buying cheap and selling dear. It has to commit a day ahead, before the prices exist. So how much is a good guess worth?)

## What I did

(Three sentences. The forecast, the planner, and the replay of history that tests them.)

## What I found

<!-- scoreboard:start -->
| Who plans the battery | Forecast error (naive = 100%) | Cheapest and dearest hours found | Profit a year | Share of the perfect profit |
| --- | --- | --- | --- | --- |
| Perfect foresight | 0% | 100% | EUR&nbsp;85,038 | ██████████&nbsp;100% |
| **My model (gbm)** | **48%** | **78%** | **EUR&nbsp;78,701** | **█████████&nbsp;93%** |
| Textbook method (lear) | 51% | 76% | EUR&nbsp;79,066 | █████████&nbsp;93% |
| Same as last week (naive) | 100% | 69% | EUR&nbsp;73,536 | █████████&nbsp;86% |

688 test days, 1 January 2025 to 19 November 2026. Days skipped for missing data: 0. Every plan was made the day before and paid at the real price. Average error in EUR per MWh: gbm 17.15, lear 18.27, naive 35.50.
<!-- scoreboard:end -->

(Two or three sentences that read the table for the reader. Start with the row that matters.)

## When a forecast pays, and when it does not

(The recommendation, from the what-if sentence on your crib sheet, in plain words.)

## What this does not cover

(Three limits, one line each.)