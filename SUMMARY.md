# Can a price forecast make a battery pay?

<!-- headline:start -->
**Over 702 days from 2025-01-01 to 2026-12-08, the gbm forecast captured 92% of what a perfect forecast would have earned, which is EUR 5,177 a year more than the naive forecast, for a battery of 1 MW and 2 MWh.**

![Running total of profit for the four players](reports/writeup_profit.png)
<!-- headline:end -->

## The question

[Placeholder]

## What I did

[Placeholder]

## What I found

<!-- scoreboard:start -->
| Who plans the battery | Forecast error (naive = 100%) | Cheapest and dearest hours found | Profit a year | Share of the perfect profit |
| --- | --- | --- | --- | --- |
| Perfect foresight | 0% | 100% | EUR&nbsp;85,861 | ██████████&nbsp;100% |
| **My model (gbm)** | **49%** | **77%** | **EUR&nbsp;79,338** | **█████████&nbsp;92%** |
| Textbook method (lear) | 52% | 76% | EUR&nbsp;79,733 | █████████&nbsp;93% |
| Same as last week (naive) | 100% | 68% | EUR&nbsp;74,161 | █████████&nbsp;86% |

702 test days, 1 January 2025 to 8 December 2026. Days skipped for missing data: 5. Every plan was made the day before and paid at the real price. Average error in EUR per MWh: gbm 18.01, lear 18.95, naive 36.41.
<!-- scoreboard:end -->

## When a forecast pays, and when it does not

[Placeholder]

## What this does not cover

[Placeholder]