"""Download Dutch day-ahead prices and build the two price tables. A day that ENTSO-E has no full set of prices for is left out and named, never filled.

Run with:  python -m src.ingest.prices
"""
import os
from pathlib import Path

import pandas as pd

TZ = "Europe/Amsterdam"                       # the auction's clock: a day is an Amsterdam day
MAX_HOLES = 7                                 # the most days without prices that one download may have. More is a broken download, not a hole
MAX_SHORT = 7                                 # the most days that the prices may end before yesterday


def download(start="2024-01-01"):
    """Fetch the raw prices from ENTSO-E (EUR per MWh, Amsterdam time)."""
    from dotenv import load_dotenv
    from entsoe import EntsoePandasClient

    load_dotenv()
    client = EntsoePandasClient(api_key=os.environ["ENTSOE_API_KEY"])
    begin = pd.Timestamp(start, tz=TZ)
    end = pd.Timestamp.now(tz=TZ).normalize() - pd.Timedelta(minutes=15)
    return client.query_day_ahead_prices("NL", start=begin, end=end)


def to_hourly(raw):
    """One price per hour, on the UTC clock."""
    hourly = raw.tz_convert("UTC").resample("h").mean()
    hourly.name = "price"
    return hourly


def whole_days(hourly):
    """Split hourly prices into the Amsterdam days that have every hour and the days that lack one. Returns the prices of the whole days, and the other days as a list."""
    local = hourly.tz_convert(TZ)
    day = local.index.normalize()
    have = local.groupby(day).count()
    hours = (have.index + pd.DateOffset(days=1) - have.index) / pd.Timedelta(hours=1)       # 23, 24 or 25: the clock changes twice a year
    lacking = have.index[have.to_numpy() < hours]
    return hourly[~day.isin(lacking)], [moment.tz_localize(None) for moment in lacking]


def to_daily(hourly):
    """One row per Amsterdam day, one column per hour of that day."""
    local = hourly.tz_convert(TZ)
    table = (local.groupby([local.index.date, local.index.hour]).mean()  # averages the repeated autumn hour
                  .unstack()                                             # rows: days, columns: hours 0 to 23
                  .interpolate(axis=1))                                  # fills the skipped spring hour
    table.index = pd.to_datetime(table.index)
    table.index.name = "delivery_date"
    table.columns = [f"h{h:02d}" for h in table.columns]
    return table


def holes(lacking, last_day):
    """The days without a full set of prices that lie before the last whole day. A day after it is only late: the prices end short, and that is counted apart."""
    return [day for day in lacking if day < last_day]


def faults(table, lacking, yesterday, max_holes=MAX_HOLES, max_short=MAX_SHORT):
    """The reasons a download must not be saved, as a list of phrases. An empty list means none."""
    found = []
    if table.shape[1] != 24 or table.isna().any().any():
        found.append("a day is incomplete")
    left_out = holes(lacking, table.index[-1])
    if len(left_out) > max_holes:
        found.append(f"{len(left_out)} days before {table.index[-1].date()} have no full set of prices, the first on {left_out[0].date()}. "
                     f"More than {max_holes} is a broken download, not a hole. Run the command again later. "
                     "If ENTSO-E really lacks them all, MAX_HOLES has to be raised")
    days_short = (pd.Timestamp(yesterday) - table.index[-1]).days
    if days_short > max_short:
        found.append(f"usable prices stop at {table.index[-1].date()}, {days_short} days short: see step 2.5")
    return found


def main():
    from sqlalchemy import create_engine

    raw = download()
    Path("data").mkdir(exist_ok=True)
    raw.tz_convert("UTC").to_csv("data/raw_prices_nl.csv", header=["price"])

    hourly, lacking = whole_days(to_hourly(raw))
    table = to_daily(hourly)
    yesterday = pd.Timestamp.now(tz=TZ).normalize().tz_localize(None) - pd.Timedelta(days=1)
    wrong = faults(table, lacking, yesterday)
    assert not wrong, "the prices cannot be saved:\n  " + "\n  ".join(wrong)

    left_out = holes(lacking, table.index[-1])
    if left_out:
        print(f"note: ENTSO-E has no full set of prices for {len(left_out)} {'day' if len(left_out) == 1 else 'days'}. "
              f"Left out, not filled: {', '.join(str(day.date()) for day in left_out)}")
    days_short = (yesterday - table.index[-1]).days
    if days_short > 0:
        print(f"note: no prices after {table.index[-1].date()} ({days_short} days short). Rerun later.")

    engine = create_engine(os.environ["DATABASE_URL"])
    hourly.to_frame().to_sql("prices_utc", engine, if_exists="replace", index_label="time_utc")
    table.to_sql("prices_daily", engine, if_exists="replace")
    print(f"saved {len(hourly)} hours and {len(table)} days")


if __name__ == "__main__":
    main()