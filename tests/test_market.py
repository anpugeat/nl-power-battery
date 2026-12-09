import json

import numpy as np
import pandas as pd
import pytest

import src.ingest.market as mk
import src.ingest.prices as px

SOURCES = list(mk.GROUPS)                                               # the eleven sources of CBS that the dashboard counts


def make_daily(start, end):
    """A stand-in table of prices by day. The price is the day's number since 1970 plus a hundredth for each hour, so every price tells which day and hour it belongs to."""
    days = pd.date_range(start, end, freq="D", name="delivery_date")
    number = (days - pd.Timestamp("1970-01-01")).days.to_numpy()
    return pd.DataFrame(number[:, None] + np.arange(24) / 100, index=days, columns=[f"h{hour:02d}" for hour in range(24)])


class Client:
    """A stand-in for ENTSO-E. It answers with a price of 50 for every hour from 5 January 2015 on, the end of the request included as the real one does, and it keeps count of what it is asked."""

    def __init__(self):
        self.asked = []

    def query_day_ahead_prices(self, zone, start, end):
        self.asked.append((zone, start.year))
        hours = pd.date_range(max(start, pd.Timestamp("2015-01-05", tz=mk.TZ)), end, freq="h")
        return pd.Series(50.0, index=hours)


def make_rows(first="2014-11", last="2026-09"):
    """A stand-in for CBS's table, in million kWh: a row for every month, and one for every quarter and year as CBS has them too. The months before 2015 have a total and no sources."""
    rows = []
    for month in pd.period_range(first, last, freq="M"):
        known = month.year >= 2015
        row = {"ID": len(rows), "Perioden": f"{month.year}MM{month.month:02d}", "InvoerTotaal_17": 1500}
        row.update({key: 100 * (place + 1) + month.month if known else None for place, key in enumerate(SOURCES)})
        row[mk.TOTAL] = sum(row[key] for key in SOURCES) if known else 9000
        rows.append(row)
        if month.month % 3 == 0:
            rows.append({**row, "ID": len(rows), "Perioden": f"{month.year}KW{month.month // 3:02d}"})
        if month.month == 12:
            rows.append({**row, "ID": len(rows), "Perioden": f"{month.year}JJ00"})
    return rows


class Reply:
    """A stand-in for one answer of CBS's website."""

    def __init__(self, page):
        self.page = page

    def raise_for_status(self):
        pass

    def json(self):
        return self.page


def test_the_day_a_year_earlier_is_364_days_back_and_the_same_weekday():
    table = mk.price_days(make_daily("2024-01-01", "2025-03-31"), make_daily("2015-01-05", "2015-12-31"))
    assert ((table["day"] - table["day_year_before"]).dt.days == 364).all()
    assert (table["day"].dt.dayofweek == table["day_year_before"].dt.dayofweek).all()
    assert np.allclose(table["price"] - table["price_year_before"], 364)        # the same hour of that day, as the stand-in's prices tell
    assert mk.YEAR_BACK == 364 and mk.YEAR_BACK % 7 == 0


def test_the_day_ten_years_earlier_is_3654_days_back_and_the_same_weekday():
    table = mk.price_days(make_daily("2024-01-01", "2025-03-31"), make_daily("2015-01-05", "2015-12-31"))
    known = table[table["day"] >= "2025-01-06"]
    assert ((known["day"] - known["day_ten_years_before"]).dt.days == 3654).all()
    assert (known["day"].dt.dayofweek == known["day_ten_years_before"].dt.dayofweek).all()
    assert np.allclose(known["price"] - known["price_ten_years_before"], 3654)
    assert known.loc[known["day"] == "2025-03-15", "ten_years_before_text"].iloc[0] == "Sat 14 Mar 2015"
    assert mk.TEN_YEARS_BACK == 3654 and mk.TEN_YEARS_BACK % 7 == 0


def test_a_day_with_no_earlier_day_keeps_24_rows_with_that_price_blank():
    table = mk.price_days(make_daily("2024-01-01", "2025-03-31"), make_daily("2015-01-05", "2015-12-31"))
    early = table[table["day"] < "2025-01-06"]                              # ten years before these five days, ENTSO-E has no Dutch prices
    assert (early.groupby("day").size() == 24).all() and early["day"].nunique() == 5
    assert early["price_ten_years_before"].isna().all() and early["day_ten_years_before"].isna().all()
    assert (early["ten_years_before_text"] == "").all()
    assert early["price"].notna().all() and early["price_year_before"].notna().all()     # the two lines that exist are still drawn


def test_every_shown_day_has_24_rows_and_the_table_starts_on_the_first_day_shown():
    daily = make_daily("2024-01-01", "2025-03-31")
    table = mk.price_days(daily, make_daily("2015-01-05", "2015-12-31"))
    assert list(table.columns) == ["day", "hour", "price", "price_year_before", "price_ten_years_before", "day_year_before",
                                   "day_ten_years_before", "day_text", "year_before_text", "ten_years_before_text"]
    assert table["day"].min() == pd.Timestamp("2025-01-01") and table["day"].max() == pd.Timestamp("2025-03-31")
    assert len(table) == 90 * 24 and (table.groupby("day")["hour"].agg(list).map(lambda hours: hours == list(range(24)))).all()
    assert table.loc[(table["day"] == "2025-03-15") & (table["hour"] == 7), "price"].iloc[0] == daily.loc["2025-03-15", "h07"]
    assert table.loc[table["day"] == "2025-03-15", "day_text"].iloc[0] == "Sat 15 Mar 2025"


def test_a_clock_change_day_has_24_prices_in_the_older_table():
    hours = pd.date_range("2015-03-23", "2015-10-31 23:00", freq="h", tz=mk.TZ)     # across 29 March and 25 October 2015
    table, lacking = mk.old_daily(pd.Series(np.arange(len(hours), dtype=float), index=hours))
    assert lacking == [] and table.shape == (223, 24) and table.notna().all().all()
    assert table.equals(px.to_daily(px.to_hourly(pd.Series(np.arange(len(hours), dtype=float), index=hours))))      # exactly what Step 2 makes


def test_an_older_day_with_an_hour_missing_is_left_out_and_named_not_filled():
    hours = pd.date_range("2015-03-23", "2015-04-05 23:00", freq="h", tz=mk.TZ)
    raw = pd.Series(50.0, index=hours)
    holed = raw.drop(raw["2015-03-25 10:00":"2015-03-25 11:00"].index).drop(raw["2015-03-29 05:00":"2015-03-29 05:00"].index)
    table, lacking = mk.old_daily(holed)
    assert lacking == [pd.Timestamp("2015-03-25"), pd.Timestamp("2015-03-29")]         # the second is the 23-hour day, short of one more
    assert len(table) == 12 and not table.index.isin(lacking).any() and table.notna().all().all()


def test_the_years_asked_for_are_those_the_ten_year_line_reaches():
    assert mk.old_years("2025-01-01", "2026-12-05") == [2015, 2016]
    assert mk.old_years("2025-01-01", "2025-06-30") == [2015]                   # and never 2014, which ENTSO-E does not have
    assert mk.old_years("2025-01-01", "2027-01-02") == [2015, 2016]             # 3,654 days before 2 January 2027 is 31 December 2016
    assert mk.old_years("2025-01-01", "2027-01-03") == [2015, 2016, 2017]


def test_a_year_already_saved_is_not_downloaded_again(tmp_path):
    client = Client()
    assert mk.pull_prices(client, [2015, 2016], folder=tmp_path, pause=0) == [2015, 2016]
    assert mk.pull_prices(client, [2015, 2016], folder=tmp_path, pause=0) == []
    assert mk.pull_prices(client, [2015, 2016, 2017], folder=tmp_path, pause=0) == [2017]
    assert client.asked == [("NL", 2015), ("NL", 2016), ("NL", 2017)]
    assert sorted(file.name for file in tmp_path.iterdir()) == ["prices_NL_2015.csv", "prices_NL_2016.csv", "prices_NL_2017.csv"]


def test_the_first_hour_of_the_next_year_is_not_kept_twice(tmp_path):
    mk.pull_prices(Client(), [2015, 2016], folder=tmp_path, pause=0)
    raw = mk.read_prices([2015, 2016], folder=tmp_path)
    assert raw.index.is_unique and raw.index.is_monotonic_increasing and str(raw.index.tz) == "UTC"
    assert raw.index[0] == pd.Timestamp("2015-01-05", tz=mk.TZ) and raw.index[-1] == pd.Timestamp("2016-12-31 23:00", tz=mk.TZ)
    table, lacking = mk.old_daily(raw)
    assert lacking == [] and len(table) == 361 + 366 and table.index[0] == pd.Timestamp("2015-01-05")


def test_twelve_full_months_come_before_the_month_so_far_and_only_it_is_marked_not_full():
    daily = make_daily("2024-01-01", "2026-11-19")
    table = mk.price_months(daily)
    assert list(table.columns) == ["month", "price_mean", "full_month"]
    assert list(table["month"]) == list(pd.date_range("2025-11-01", "2026-11-01", freq="MS"))
    assert list(table["full_month"]) == [True] * 12 + [False]
    assert np.isclose(table["price_mean"].iloc[-1], daily.loc["2026-11-01":"2026-11-19"].to_numpy().mean())
    assert np.isclose(table["price_mean"].iloc[3], daily.loc["2026-02-01":"2026-02-28"].to_numpy().mean())


def test_a_month_that_ends_on_its_last_day_is_a_full_month():
    table = mk.price_months(make_daily("2024-01-01", "2026-11-30"))
    assert len(table) == 13 and table["full_month"].all() and table["month"].iloc[-1] == pd.Timestamp("2026-11-01")


def test_a_day_without_prices_does_not_turn_a_month_that_is_over_into_the_month_so_far():
    daily = make_daily("2024-01-01", "2026-12-08").drop(pd.Timestamp("2026-11-21"))       # ENTSO-E has no prices for 21 November 2026
    table = mk.price_months(daily)
    assert list(table["month"]) == list(pd.date_range("2025-12-01", "2026-12-01", freq="MS"))
    assert list(table["full_month"]) == [True] * 12 + [False]                           # November is over. Only December is the month so far
    november = daily.loc["2026-11-01":"2026-11-30"]
    assert len(november) == 29 and np.isclose(table["price_mean"].iloc[-2], november.to_numpy().mean())    # the average of the days it has


def test_a_day_without_prices_is_not_among_the_days_shown_and_leaves_a_blank_a_year_later():
    gone = pd.Timestamp("2025-03-01")
    table = mk.price_days(make_daily("2024-01-01", "2026-03-31").drop(gone), make_daily("2015-01-05", "2016-12-31"))
    assert gone not in set(table["day"]) and table["day"].nunique() == 455 - 1 and (table.groupby("day").size() == 24).all()
    later = table[table["day"] == gone + pd.Timedelta(days=mk.YEAR_BACK)]               # 28 February 2026, whose day a year earlier is the missing one
    assert len(later) == 24 and later["price"].notna().all()
    assert later["price_year_before"].isna().all() and later["day_year_before"].isna().all() and (later["year_before_text"] == "").all()


def test_no_month_is_shown_that_the_day_viewer_cannot_open():
    table = mk.price_months(make_daily("2024-01-01", "2025-04-09"))               # a click on a month opens its first day
    assert list(table["month"]) == list(pd.date_range("2025-01-01", "2025-04-01", freq="MS")) and list(table["full_month"]) == [True] * 3 + [False]


def test_the_older_prices_must_end_before_the_stored_prices_begin():
    daily = make_daily("2024-01-01", "2025-03-31")
    assert mk.price_faults(daily, make_daily("2015-01-05", "2016-12-31")) == []
    assert "must stay apart" in mk.price_faults(daily, make_daily("2015-01-05", "2024-01-01"))[0]
    holed = daily.copy()
    holed.iloc[5, 7] = np.nan
    assert "24 prices" in mk.price_faults(holed, make_daily("2015-01-05", "2016-12-31"))[0]


def test_cbs_is_fetched_page_by_page_and_kept_as_it_came(tmp_path):
    rows, asked = make_rows(), []

    def get(url, timeout):
        asked.append(url)
        return Reply({"value": rows[:100], "odata.nextLink": "https://next.page"} if url == mk.CBS else {"value": rows[100:]})

    assert mk.pull_cbs(folder=tmp_path, get=get) == rows
    assert asked == [mk.CBS, "https://next.page"] and mk.CBS.endswith("84575NED/TypedDataSet?$format=json")
    assert json.loads((tmp_path / mk.SAVED_CBS).read_text()) == rows


def test_only_the_months_from_2015_on_are_kept():
    mix, unfinished, empty = mk.monthly_mix(make_rows())
    assert unfinished == [] and empty == [] and list(mix.index) == list(pd.date_range("2015-01-01", "2026-09-01", freq="MS"))     # no quarter, no year, no 2014
    assert list(mix.columns) == [*mk.ORDER, "total"] and mix.index.name == "month"


def test_each_source_of_cbs_counts_in_one_group_and_the_nine_add_up_to_its_total():
    mix = mk.monthly_mix(make_rows())[0]
    assert set(mk.GROUPS.values()) == set(mk.ORDER) and len(mk.ORDER) == 9
    june = mix.loc["2026-06-01"]
    assert june["Coal"] == 100 * (SOURCES.index("Kolen_6") + 1) + 6
    assert june["Other"] == sum(100 * (SOURCES.index(key) + 1) + 6 for key in ("Olieproducten_7", "Waterkracht_11", "OverigeBronnen_16"))
    assert june[list(mk.ORDER)].sum() == june["total"] and mk.mix_faults(mix) == []


def test_a_source_that_counts_in_no_group_is_reported():
    rows = make_rows()
    for row in rows:
        if row["Perioden"] == "2026MM06":
            row[mk.TOTAL] += 700                                            # as if CBS had a new source of 700 that GROUPS does not name
    found = mk.mix_faults(mk.monthly_mix(rows)[0])
    assert len(found) == 1 and "June 2026" in found[0] and "GROUPS" in found[0]
    for row in rows:
        if row["Perioden"] == "2026MM06":
            row[mk.TOTAL] -= 700 - mk.ROUNDING                              # a difference as small as CBS's rounding is no fault
    assert mk.mix_faults(mk.monthly_mix(rows)[0]) == []


def test_a_blank_source_counts_as_zero_when_the_rest_adds_up_to_cbs_total():
    rows = make_rows()
    for row in rows:
        if row["Perioden"] in ("2017MM05", "2017MM06"):                     # the one nuclear plant stood still, and CBS leaves its figure blank
            row[mk.TOTAL] -= row["Kernenergie_4"]
            row["Kernenergie_4"] = None
    mix, unfinished, empty = mk.monthly_mix(rows)
    assert unfinished == [] and empty == ["Nuclear in May 2017", "Nuclear in June 2017"]
    assert mix.loc["2017-05-01", "Nuclear"] == 0 and mix.loc["2017-07-01", "Nuclear"] > 0 and mk.mix_faults(mix) == []


def test_a_blank_that_hides_power_a_blank_total_and_a_missing_month_are_reported():
    rows = make_rows()
    for row in rows:
        if row["Perioden"] == "2020MM04":
            row["Zonnestroom_15"] = None                                    # the total still counts the solar power of that month
    found = mk.mix_faults(mk.monthly_mix(rows)[0])
    assert len(found) == 1 and "April 2020" in found[0] and "blank where it made power" in found[0]
    rows = make_rows()
    for row in rows:
        if row["Perioden"] == "2021MM03":
            row[mk.TOTAL] = None
    assert mk.mix_faults(mk.monthly_mix(rows)[0]) == ["CBS has no total for March 2021, in the middle of its table"]
    gone = [row for row in make_rows() if row["Perioden"] != "2019MM02"]
    assert "a month is missing" in " ".join(mk.mix_faults(mk.monthly_mix(gone)[0]))


def test_the_newest_months_without_figures_are_left_out_and_named():
    rows = make_rows(last="2026-11")
    for row in rows:
        if row["Perioden"] in ("2026MM10", "2026MM11"):
            row.update({key: None for key in (mk.TOTAL, *SOURCES)})         # CBS lists the month before its figures are in
    mix, unfinished, empty = mk.monthly_mix(rows)
    assert unfinished == [pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-01")] and empty == []
    assert mix.index[-1] == pd.Timestamp("2026-09-01") and mk.mix_faults(mix) == []


def test_a_changed_layout_at_cbs_stops_the_run_with_the_name_of_the_column():
    rows = [{key: value for key, value in row.items() if key != "Kolen_6"} for row in make_rows()]
    with pytest.raises(AssertionError, match="Kolen_6"):
        mk.monthly_mix(rows)


def test_the_current_year_stops_at_the_latest_month_cbs_has():
    mix = mk.monthly_mix(make_rows())[0]
    table = mk.generation_table(mix)
    assert list(table.columns) == ["month", "year", "source", "source_order", "twh", "twh_full_year", "twh_part_year",
                                   "this_year_so_far", "percent_so_far", "covered"]
    assert len(table) == len(mix) * 9 and not table.duplicated(["month", "source"]).any()
    assert (table["covered"] == "January to September 2026").all()
    now = table[table["this_year_so_far"]]
    assert set(now["year"]) == {2026} and now["month"].max() == pd.Timestamp("2026-09-01")
    assert now["twh_full_year"].isna().all() and now["twh_part_year"].notna().all()
    before = table[~table["this_year_so_far"]]
    assert before["twh_part_year"].isna().all() and before["twh_full_year"].notna().all() and before["percent_so_far"].isna().all()
    assert np.isclose(table["twh"].sum() * 1000, mix[list(mk.ORDER)].to_numpy().sum())                 # 1,000 million kWh is 1 TWh
    shares = now.groupby("source")["percent_so_far"].agg(["min", "max"])
    assert (shares["min"] == shares["max"]).all() and np.isclose(shares["min"].sum(), 100)        # the same figure on every row of a source
    assert np.isclose(shares.loc["Gas", "min"], 100 * now.loc[now["source"] == "Gas", "twh"].sum() / now["twh"].sum())
    assert dict(zip(table["source"], table["source_order"])) == {name: place + 1 for place, name in enumerate(mk.ORDER)}


def test_a_year_with_all_twelve_months_counts_as_a_full_year():
    table = mk.generation_table(mk.monthly_mix(make_rows(last="2026-12"))[0])
    assert (table["covered"] == "January to December 2026").all() and table["twh_part_year"].isna().all()
    assert table.loc[table["this_year_so_far"], "percent_so_far"].notna().all()
    alone = mk.generation_table(mk.monthly_mix(make_rows(last="2027-01"))[0])
    assert (alone["covered"] == "January 2027").all() and set(alone.loc[alone["twh_part_year"].notna(), "year"]) == {2027}