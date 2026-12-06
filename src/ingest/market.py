"""the market's background. Download the Dutch prices of ten years ago from ENTSO-E and the Dutch electricity mix from CBS, keep both apart from everything the model reads, and shape the three tables the Market tab draws.

Run with:  python -m src.ingest.market
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect

import src.ingest.prices as px

ZONE = "NL"
TZ = "Europe/Amsterdam"
RAW = "data/raw/market"                       # every download is kept here: one file per year of prices, and CBS's table as it came
FIRST_SHOWN = "2025-01-01"                    # the first day the Market tab can show. From here on, the day a year earlier is in store
FIRST_PRICES = 2015                           # ENTSO-E's Dutch prices begin on 5 January 2015, so no earlier year is asked for
YEAR_BACK = 364                               # days back to the same weekday a year earlier: 52 weeks
TEN_YEARS_BACK = 3654                         # days back to the same weekday ten years earlier: 522 weeks
MONTHS_SHOWN = 13                             # the monthly chart holds twelve full months and the month so far
CBS = "https://opendata.cbs.nl/ODataApi/OData/84575NED/TypedDataSet?$format=json"     # CBS's electricity balance, table 84575NED
SAVED_CBS = "cbs_84575NED.json"               # the name CBS's table is kept under, in RAW
FIRST_MONTH = "2015-01-01"                    # CBS has every source for every month from here on
TOTAL = "NettoProductieTotaal_3"              # CBS's own total of net production. The nine groups must add up to it
GROUPS = {                                    # each source in CBS's table, and the group of the dashboard it counts in
    "Kolen_6": "Coal",
    "Aardgas_8": "Gas",
    "WindenergieOpLand_13": "Wind onshore",
    "WindenergieOpZee_14": "Wind offshore",
    "Kernenergie_4": "Nuclear",
    "Biomassa_9": "Biomass",
    "OverigeBrandstoffenNietHernieuwbaar_10": "Waste",     # the part of waste that is not biomass
    "Zonnestroom_15": "Solar",
    "Olieproducten_7": "Other",
    "Waterkracht_11": "Other",
    "OverigeBronnen_16": "Other",
}
ORDER = ("Coal", "Gas", "Wind onshore", "Wind offshore", "Nuclear", "Biomass", "Waste", "Solar", "Other")   # the stack, from the bottom up
ROUNDING = 6                                  # CBS rounds every figure to a whole million kWh, so eleven sources can miss their total by this much


def old_years(first_shown, last_day, back=TEN_YEARS_BACK, first_year=FIRST_PRICES):
    """The calendar years the ten-year line reaches into, for the days from `first_shown` to `last_day`."""
    reach = pd.Timedelta(days=back)
    start, end = pd.Timestamp(first_shown) - reach, pd.Timestamp(last_day) - reach
    return [year for year in range(start.year, end.year + 1) if year >= first_year]


def pull_prices(client, years, folder=RAW, pause=1.0):
    """Fetch each year of prices that is not saved yet, with Step 2's call, and save it as it arrives. Returns the years it asked ENTSO-E for."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    asked = []
    for year in years:
        file = folder / f"prices_{ZONE}_{year}.csv"
        if file.exists():                                   # a year that is saved is never fetched twice
            continue
        start, end = pd.Timestamp(f"{year}-01-01", tz=TZ), pd.Timestamp(f"{year + 1}-01-01", tz=TZ)
        raw = client.query_day_ahead_prices(ZONE, start=start, end=end)
        raw[raw.index < end].tz_convert("UTC").to_csv(file, header=["price"])       # the reply ends with the first hour of the next year
        asked.append(year)
        time.sleep(pause)
    return asked


def read_prices(years, folder=RAW):
    """The saved years as one series of raw prices, on the UTC clock."""
    raw = pd.concat(pd.read_csv(Path(folder) / f"prices_{ZONE}_{year}.csv", index_col=0)["price"] for year in years)
    raw.index = pd.to_datetime(raw.index, utc=True)
    return raw[~raw.index.duplicated()].sort_index()


def whole_days(hourly):
    """Split hourly prices into the Amsterdam days that have every hour and the days that lack one. Returns the prices of the whole days, and the other days as a list."""
    local = hourly.tz_convert(TZ)
    day = local.index.normalize()
    have = local.groupby(day).count()
    hours = (have.index + pd.DateOffset(days=1) - have.index) / pd.Timedelta(hours=1)       # 23, 24 or 25: the clock changes twice a year
    lacking = have.index[have.to_numpy() < hours]
    return hourly[~day.isin(lacking)], [moment.tz_localize(None) for moment in lacking]


def old_daily(raw):
    """One row per whole Amsterdam day of the older prices and one column per hour, made by Step 2's own functions. Returns the table, and the days left out because they lack an hour."""
    kept, lacking = whole_days(px.to_hourly(raw))
    return px.to_daily(kept), lacking


def earlier(days, back):
    """The day `back` days before each day. It is the same weekday whenever `back` is a whole number of weeks."""
    return pd.DatetimeIndex(days) - pd.Timedelta(days=back)


def in_words(days):
    """Each day as the dashboard prints it, such as Sat 14 Mar 2026. A day that is blank gives no words."""
    return ["" if pd.isna(day) else f"{day:%a} {day.day} {day:%b %Y}" for day in days]


def price_days(daily, old, first=FIRST_SHOWN):
    """One row per hour of every stored day from `first` on: the price, the price at the same hour on the same weekday a year and ten years earlier, and those two days. A day with no earlier day on record keeps its 24 rows, with that price blank."""
    every = pd.concat([old, daily]).sort_index()            # side by side for this look-up alone. Nothing is saved from it
    shown = daily[daily.index >= pd.Timestamp(first)]
    table = pd.DataFrame({"day": shown.index.repeat(shown.shape[1]), "hour": np.tile(np.arange(shown.shape[1]), len(shown)),
                          "price": shown.to_numpy().ravel()})
    days, words = {}, {"day_text": in_words(shown.index)}
    for name, back in (("year_before", YEAR_BACK), ("ten_years_before", TEN_YEARS_BACK)):
        then = earlier(shown.index, back)
        table[f"price_{name}"] = every.reindex(then).to_numpy().ravel()
        days[f"day_{name}"] = then.where(then.isin(every.index))
        words[f"{name}_text"] = in_words(days[f"day_{name}"])
    for column, values in {**days, **words}.items():
        table[column] = np.repeat(np.asarray(values), shown.shape[1])
    return table


def price_months(daily, months=MONTHS_SHOWN, first=FIRST_SHOWN):
    """One row per month for the latest months the Market tab can show: the average of the month's hourly prices, and whether the month is complete."""
    daily = daily[daily.index >= pd.Timestamp(first)]       # a click on a month opens its first day, so that day must be one the tab can show
    month = daily.index.to_period("M")
    table = pd.DataFrame({"price_mean": daily.mean(axis=1).groupby(month).mean(), "days": daily.groupby(month).size()}).tail(months)
    starts = table.index.to_timestamp()
    return pd.DataFrame({"month": starts, "price_mean": table["price_mean"].to_numpy(),
                         "full_month": table["days"].to_numpy() == starts.days_in_month.to_numpy()})


def pull_cbs(folder=RAW, get=None):
    """Fetch CBS's whole table, page by page, and keep it as it came. It is one small request and CBS revises its figures, so it is fetched afresh on every run. Returns the rows."""
    get = get or requests.get
    rows, url = [], CBS
    while url:
        reply = get(url, timeout=60)
        reply.raise_for_status()
        page = reply.json()
        rows += page["value"]
        url = page.get("odata.nextLink")                    # a long table comes in pages, and each page names the next
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / SAVED_CBS).write_text(json.dumps(rows))
    return rows


def monthly_mix(rows, first=FIRST_MONTH):
    """CBS's rows as one row per month from `first` on and one column per group, in million kWh, with CBS's own total beside them. CBS leaves a figure blank where a source made nothing, so a blank source counts as zero. Returns the table, the months at the end that have no figures yet, and the blanks that were counted as zero."""
    table = pd.DataFrame(rows)
    absent = [key for key in ("Perioden", TOTAL, *GROUPS) if key not in table.columns]
    assert not absent, f"CBS's table has no column called {absent}. Its layout has changed, so GROUPS must change with it"
    period = table["Perioden"].str.strip()
    months = table[period.str.fullmatch(r"\d{4}MM\d{2}")]                           # 2026MM09 is a month. 2026KW03 and 2026JJ00 are not
    months = months.set_axis(pd.to_datetime(period[months.index].str.replace("MM", "-") + "-01"), axis=0).rename_axis("month")
    months = months.sort_index().loc[first:]
    sources = months[list(GROUPS)].astype(float)
    known = months[TOTAL].notna() & sources.notna().any(axis=1)                     # a month has figures once it has a total and a source
    assert known.any(), f"CBS's table has no month from {first} on with figures"
    last = known[known].index.max()
    mix = pd.DataFrame({group: sources[[key for key, name in GROUPS.items() if name == group]].fillna(0).sum(axis=1) for group in ORDER})
    mix["total"] = months[TOTAL].astype(float)
    empty = [f"{GROUPS[key]} in {month:%B %Y}" for month, row in sources.loc[:last].iterrows() for key in GROUPS if pd.isna(row[key])]
    return mix.loc[:last], list(mix.index[mix.index > last]), empty


def mix_faults(mix):
    """The ways the monthly mix fails to be whole and to add up, as a list of phrases. An empty list means none."""
    found = []
    blank = mix["total"].isna()
    if blank.any():
        found.append(f"CBS has no total for {mix.index[blank][0]:%B %Y}, in the middle of its table")
    if list(mix.index) != list(pd.date_range(mix.index[0], mix.index[-1], freq="MS")):
        found.append("a month is missing from CBS's table, or is there twice")
    apart = (mix[list(ORDER)].sum(axis=1) - mix["total"]).abs()
    if (apart > ROUNDING).any():
        month = apart.idxmax()
        found.append(f"the nine groups add up to {mix.loc[month, list(ORDER)].sum():,.0f} million kWh in {month:%B %Y} and CBS's own total is "
                     f"{mix.loc[month, 'total']:,.0f}. A source of CBS's is missing from GROUPS, is counted twice, or is blank where it made power")
    return found


def covered(months):
    """The months of one year in words, such as January to September 2026."""
    return f"{months[0]:%B %Y}" if len(months) == 1 else f"{months[0]:%B} to {months[-1]:%B %Y}"


def generation_table(mix):
    """One row per month and group: the energy in TWh, once more in one column for the months of a complete year or in another for the months of a year that is not complete, the group's percentage of the latest year, and the words that say which months that year covers."""
    twh = mix[list(ORDER)].div(1000).rename_axis(columns="source").stack().rename("twh").reset_index()
    year = twh["month"].dt.year
    full = year.map(mix.groupby(mix.index.year).size() == 12)
    latest = mix.index[mix.index.year == mix.index[-1].year]
    so_far = mix.loc[latest, list(ORDER)].sum()
    return pd.DataFrame({"month": twh["month"], "year": year, "source": twh["source"], "source_order": twh["source"].map(ORDER.index) + 1,
                         "twh": twh["twh"], "twh_full_year": twh["twh"].where(full), "twh_part_year": twh["twh"].where(~full),
                         "this_year_so_far": year == latest[0].year,
                         "percent_so_far": twh["source"].map(100 * so_far / so_far.sum()).where(year == latest[0].year), "covered": covered(latest)})


def price_faults(daily, old):
    """The ways the two price tables fail to be whole and apart, as a list of phrases. An empty list means none."""
    found = []
    for name, table in (("prices_daily", daily), ("the older prices", old)):
        if table.shape[1] != 24 or table.isna().any().any() or not table.index.is_unique:
            found.append(f"{name} does not have 24 prices for every day, once")
    if len(old) and len(daily) and old.index[-1] >= daily.index[0]:
        found.append(f"the older prices run to {old.index[-1].date()}, past the first stored day, {daily.index[0].date()}. The two must stay apart")
    return found


def read_daily(engine, name="prices_daily"):
    """A table of prices by day as it is stored: one row per day and one column per hour."""
    table = pd.read_sql_table(name, engine, index_col="delivery_date")
    table.index = pd.to_datetime(table.index)
    return table.sort_index()


def read_tables(engine):
    """What the export needs: Step 2's prices by day, the older prices by day, and the mix by month."""
    stored = inspect(engine).get_table_names()
    absent = [name for name in ("prices_daily", "old_prices_daily", "generation_monthly") if name not in stored]
    assert not absent, f"the database has no table called {absent}. Run python -m src.ingest.market first"
    mix = pd.read_sql_table("generation_monthly", engine, index_col="month")
    mix.index = pd.to_datetime(mix.index)
    return read_daily(engine), read_daily(engine, "old_prices_daily"), mix.sort_index()


def main():
    from entsoe import EntsoePandasClient

    load_dotenv()
    engine = create_engine(os.environ["DATABASE_URL"])
    daily = read_daily(engine)
    assert len(daily) and daily.index[-1] >= pd.Timestamp(FIRST_SHOWN), f"prices_daily has no day from {FIRST_SHOWN} on. Run Step 2's command"
    years = old_years(FIRST_SHOWN, daily.index[-1])
    client = EntsoePandasClient(api_key=os.environ["ENTSOE_API_KEY"], retry_count=1)
    asked = pull_prices(client, years)
    old, lacking = old_daily(read_prices(years))
    mix, unfinished, empty = monthly_mix(pull_cbs())
    wrong = price_faults(daily, old) + mix_faults(mix)
    assert not wrong, "the market's tables do not hold together:\n  " + "\n  ".join(wrong)
    shown = price_days(daily, old)
    months = generation_table(mix)

    print(f"note: older prices for {years}: {len(asked)} fetched from ENTSO-E now, {len(years) - len(asked)} read from {RAW}")
    print(f"note: the older prices cover {len(old)} days, from {old.index[0].date()} to {old.index[-1].date()}")
    if lacking:
        print(f"note: {len(lacking)} older days lack an hour and are left out, not filled. The first: {', '.join(str(day.date()) for day in lacking[:5])}")
    none = shown.loc[shown["day_ten_years_before"].isna(), "day"].drop_duplicates()
    print(f"note: the Market tab can show {shown['day'].nunique()} days, from {shown['day'].min().date()} to {shown['day'].max().date()}. "
          f"{len(none)} of them have no day ten years earlier on record")
    print(f"note: CBS's mix covers {len(mix)} months, from {mix.index[0]:%B %Y} to {mix.index[-1]:%B %Y}. The latest year covers {months['covered'].iloc[0]}")
    if unfinished:
        print(f"note: CBS's newest months have no figures yet and are left out: {', '.join(f'{month:%B %Y}' for month in unfinished)}")
    if empty:
        print(f"note: CBS leaves {len(empty)} figures blank where a source made nothing. They count as zero. The first: {', '.join(empty[:5])}")
    print("net production by year, TWh:")
    print(mix.groupby(mix.index.year).sum().div(1000).round(1).rename_axis("year").to_string())

    old.to_sql("old_prices_daily", engine, if_exists="replace")
    mix.to_sql("generation_monthly", engine, if_exists="replace")
    print(f"saved {len(old)} days of older prices and {len(mix)} months of the mix")


if __name__ == "__main__":
    main()