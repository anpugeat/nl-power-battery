import numpy as np
import pandas as pd

import src.ingest.prices as px

TZ = "Europe/Amsterdam"
GONE = pd.Timestamp("2026-11-21")                 # the day ENTSO-E has no prices for


def make_raw(start="2026-11-18", end="2026-11-25 23:45", without=()):
    """A stand-in for ENTSO-E's answer: a price for every quarter hour on the Amsterdam clock, counting up from zero, so every price tells where it belongs. Each pair in `without` is a stretch that is taken out, both ends included."""
    moments = pd.date_range(start, end, freq="15min", tz=TZ)
    raw = pd.Series(np.arange(len(moments), dtype=float), index=moments)
    for first, last in without:
        raw = raw.drop(raw[first:last].index)
    return raw


def make_year():
    """A stand-in for a whole year's answer, as Step 2 wrote it: hourly, then quarter-hourly from 1 October 2025, across both clock changes."""
    a = pd.date_range("2025-01-01", "2025-09-30 23:00", freq="h", tz=TZ)
    b = pd.date_range("2025-10-01", "2025-12-31 23:45", freq="15min", tz=TZ)
    index = a.append(b)
    return pd.Series(range(len(index)), index=index, dtype=float)


def daily_of(raw):
    """What the command makes of an answer: the prices of the whole days by hour and by day, and the days that lack an hour."""
    hourly, lacking = px.whole_days(px.to_hourly(raw))
    return hourly, px.to_daily(hourly), lacking


def test_hourly_has_no_gaps():
    hourly = px.to_hourly(make_year())
    assert hourly.isna().sum() == 0
    assert len(hourly) == 365 * 24


def test_every_day_has_24_prices():
    hourly, table, lacking = daily_of(make_year())
    assert lacking == [] and table.shape == (365, 24)
    assert table.isna().sum().sum() == 0


def test_four_quarter_hours_become_one_price_on_the_utc_clock():
    hourly = px.to_hourly(make_raw("2026-11-20", "2026-11-20 23:45"))
    assert hourly.name == "price" and str(hourly.index.tz) == "UTC" and len(hourly) == 24
    assert hourly.index[0] == pd.Timestamp("2026-11-19 23:00", tz="UTC")          # midnight in Amsterdam, in winter
    assert hourly.iloc[0] == 1.5 and hourly.iloc[1] == 5.5                        # the average of 0, 1, 2, 3 and of 4, 5, 6, 7


def test_every_whole_day_has_24_prices_and_both_clock_changes_are_handled():
    for start, end, change in (("2026-03-28", "2026-03-30 23:45", "2026-03-29"), ("2026-10-24", "2026-10-26 23:45", "2026-10-25")):
        hourly, table, lacking = daily_of(make_raw(start, end))
        assert lacking == [] and table.shape == (3, 24) and table.notna().all().all()
        assert list(table.columns) == [f"h{hour:02d}" for hour in range(24)] and table.index.name == "delivery_date"
        day = table.loc[change]
        if change == "2026-03-29":                                                # 02:00 does not happen: it gets the middle of its neighbours
            assert day["h02"] == (day["h01"] + day["h03"]) / 2
        else:                                                                     # 02:00 happens twice: the two are averaged
            assert day["h02"] == day["h01"] + 6 and day["h03"] == day["h02"] + 6  # hours 4 apart, and 8 across the doubled one


def test_prices_without_a_hole_are_all_kept():
    raw = make_raw()
    hourly, table, lacking = daily_of(raw)
    assert lacking == [] and hourly.equals(px.to_hourly(raw)) and len(table) == 8


def test_a_day_without_prices_is_left_out_and_every_day_after_it_is_kept():
    hourly, table, lacking = daily_of(make_raw(without=[("2026-11-21 00:00", "2026-11-21 23:45")]))
    assert lacking == [GONE]
    assert list(table.index) == [pd.Timestamp(f"2026-11-{day}") for day in (18, 19, 20, 22, 23, 24, 25)]      # before this change: 18, 19, 20
    assert table.notna().all().all() and hourly.notna().all() and len(hourly) == 7 * 24                         # nothing is filled in
    whole = px.to_daily(px.to_hourly(make_raw()))
    assert table.equals(whole.drop(GONE))                                                                       # and nothing else has changed
    assert px.holes(lacking, table.index[-1]) == [GONE]


def test_a_day_that_lacks_a_single_hour_is_left_out_whole_and_never_filled():
    hourly, table, lacking = daily_of(make_raw(without=[("2026-11-19 10:00", "2026-11-19 10:45")]))
    assert lacking == [pd.Timestamp("2026-11-19")] and pd.Timestamp("2026-11-19") not in table.index and len(table) == 7
    hourly, table, lacking = daily_of(make_raw("2026-03-28", "2026-03-30 23:45", without=[("2026-03-29 05:00", "2026-03-29 05:45")]))
    assert lacking == [pd.Timestamp("2026-03-29")] and len(table) == 2            # the 23-hour day, short of one more


def test_days_missing_at_the_end_are_late_and_not_holes():
    hourly, table, lacking = daily_of(make_raw(end="2026-11-25 14:45"))           # the last day stops in the afternoon
    assert lacking == [pd.Timestamp("2026-11-25")] and table.index[-1] == pd.Timestamp("2026-11-24")
    assert px.holes(lacking, table.index[-1]) == []
    assert px.faults(table, lacking, yesterday="2026-11-25") == []                # one day short is allowed, and noted


def test_one_hole_is_accepted_and_more_than_seven_are_a_broken_download():
    hourly, table, lacking = daily_of(make_raw(without=[("2026-11-21 00:00", "2026-11-21 23:45")]))
    assert px.faults(table, lacking, yesterday="2026-11-25") == []

    stretches = [(f"2026-10-{day:02d} 00:00", f"2026-10-{day:02d} 23:45") for day in range(2, 18, 2)]       # eight days, every other one
    hourly, table, lacking = daily_of(make_raw("2026-10-01", "2026-10-20 23:45", without=stretches))
    assert len(lacking) == 8 and len(table) == 12
    found = px.faults(table, lacking, yesterday="2026-10-20")
    assert len(found) == 1 and found[0].startswith("8 days before 2026-10-20 have no full set of prices, the first on 2026-10-02. "
                                                   "More than 7 is a broken download, not a hole.")
    assert px.faults(table, lacking[:7], yesterday="2026-10-20") == []            # seven is the most


def test_prices_that_end_more_than_a_week_before_yesterday_stop_the_command_as_before():
    hourly, table, lacking = daily_of(make_raw())
    assert px.faults(table, lacking, yesterday="2026-12-02") == []                # seven days short
    assert px.faults(table, lacking, yesterday="2026-12-03") == ["usable prices stop at 2026-11-25, 8 days short: see step 2.5"]