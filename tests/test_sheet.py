import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.dispatch.battery as bat
import src.dispatch.plans as pl
import src.live.daily as live
import src.live.sheet as sh
import src.report.tableau as tab

TZ = "Europe/Amsterdam"
NOW = pd.Timestamp("2026-10-27 10:20", tz=TZ)          # the morning these tests run on: the page for the 28th is five minutes old
WRITTEN = {"2026-10-24": "09:45:00", "2026-10-26": "12:30:00", "2026-10-27": "10:15:00", "2026-10-28": "10:15:00"}
SCORED = ["2026-10-24", "2026-10-26", "2026-10-27"]    # the 28th still waits for its prices, and nothing was written for the 25th


def real_day(day, seed=0):
    """A day's 24 real prices: cheap at night and dear in the evening, so that a battery has something to trade on."""
    day = pd.Timestamp(day)
    hours = pd.date_range(day, periods=24, freq="h", name="delivery_time")
    noise = np.random.default_rng(seed + day.dayofyear).normal(0, 3, 24)
    return pd.Series(70 + 35 * np.sin((hours.hour - 13) / 24 * 2 * np.pi) + noise, index=hours).round(2)


def make_page(day):
    """A morning's page for a day, as Step 9 writes it: two forecasts, in cents, and the plan made from each."""
    real, noise = real_day(day), np.random.default_rng(1000 + pd.Timestamp(day).dayofyear)
    page = pd.DataFrame({"gbm": (real + noise.normal(0, 4, 24)).round(2), "naive": (real + noise.normal(0, 12, 24)).round(2)})
    for name in ("gbm", "naive"):
        charge, discharge = bat.plan_battery(page[name].to_numpy())
        page[f"{name}_plan"] = discharge - charge
    return page


def make_record(folder, written=WRITTEN, scored=SCORED):
    """A record in a folder, made with Step 9's own functions: a page for each written day, made at the given Amsterdam time on the day before, and a line on the scoreboard for each scored day."""
    for day, clock in written.items():
        made_at = (pd.Timestamp(day) - pd.Timedelta(days=1) + pd.Timedelta(clock)).tz_localize(TZ)
        live.write_day(make_page(day), day, made_at, folder)
    lines = {}
    for day in scored:
        page, made_at = live.read_day(live.day_file(folder, day))
        lines[pd.Timestamp(day)] = live.score_day(page, made_at, real_day(day))
    if lines:
        pd.DataFrame.from_dict(lines, orient="index").rename_axis("delivery_date").to_csv(Path(folder) / live.SCORES)
    return folder


def make_tables(folder, kind=sh.RECORD, now=NOW):
    """The three tables for a record in a folder, with the real prices of its newest scored day."""
    pages, made, scores = sh.read_record(folder)
    real = real_day(sh.newest_scored(scores)) if len(scores) else pd.Series(dtype=float)
    return sh.build(pages, made, scores, real, now, kind), scores


class Tab:
    """Stand-in for one tab of a Google Sheet: a grid of cells, as large as a new tab, that remembers what was done to it."""

    def __init__(self, rows=1000, cols=26):
        self.cells, self.done = [[""] * cols for _ in range(rows)], []

    def resize(self, rows, cols):
        self.done.append("resize")
        taller = self.cells + [[""] * cols for _ in range(rows)]
        self.cells = [(row + [""] * cols)[:cols] for row in taller[:rows]]

    def update(self, values, range_name, raw=True):
        assert range_name == "A1" and raw is False, "the sheet must read the values as a person would have typed them"
        self.done.append("update")
        for r, row in enumerate(values):
            for c, value in enumerate(row):
                self.cells[r][c] = value                # outside the grid this fails, as a real tab would

    def get_all_values(self):
        return [[str(value) for value in row] for row in self.cells]


class Book:
    """Stand-in for the Google Sheet: its three tabs."""

    def __init__(self):
        self.tabs = {name: Tab() for name in sh.TABS}

    def worksheet(self, name):
        return self.tabs[name]

    def cells(self):
        return {name: [list(row) for row in sheet.cells] for name, sheet in self.tabs.items()}


def run_in(folder, monkeypatch, environment, book=None, fetch=real_day):
    """Run the command inside a folder, with a stand-in sheet and stand-in prices. Returns what it did, what it said, and the sheet."""
    monkeypatch.chdir(folder)
    said, book = [], Book() if book is None else book
    done = sh.run(environment, NOW, fetch=fetch, opened=lambda environment: book, say=said.append)
    return done, said, book


GITHUB = {"GITHUB_ACTIONS": "true"}                    # what GitHub's machine sets, and how Step 9 knows it


def test_the_days_tab_starts_with_the_columns_of_the_exports_live_file(tmp_path):
    folder = make_record(tmp_path / "live")
    tables, _ = make_tables(folder)
    wanted = tab.live_table(*tab.read_live(folder))
    assert list(tables["days"].columns[:len(wanted.columns)]) == list(wanted.columns)
    pd.testing.assert_frame_equal(tables["days"][list(wanted.columns)], wanted)


def test_time_to_spare_is_counted_to_noon_in_amsterdam_on_the_day_before_delivery(tmp_path):
    days = make_tables(make_record(tmp_path / "live"))[0]["days"].set_index("delivery_date")
    assert days.loc["2026-10-24", "minutes_to_spare"] == 135.0 and days.loc["2026-10-24", "hours_to_spare"] == 2.25
    assert days.loc["2026-10-26", "minutes_to_spare"] == -30.0          # made on the Sunday the clocks went back, half an hour after noon
    assert days.loc["2026-10-27", "made_at"] == pd.Timestamp("2026-10-26 10:15")


def test_a_morning_with_no_forecast_is_a_row_marked_missed_on_the_line_of_the_close(tmp_path):
    days = make_tables(make_record(tmp_path / "live"))[0]["days"].set_index("delivery_date")
    assert list(days.index) == list(pd.date_range("2026-10-24", "2026-10-28"))
    assert days["status"].tolist() == ["On time", "Missed", "Late", "On time", "On time"]
    missed = days.loc["2026-10-25"]
    assert not missed["written"] and not missed["on_time"] and pd.isna(missed["made_at"]) and pd.isna(missed["hours_to_spare"])
    assert missed["dot_height"] == 0.0 and days.loc["2026-10-26", "dot_height"] == -0.5 and days.loc["2026-10-27", "dot_height"] == 1.75
    assert days["profit_gbm"].notna().tolist() == [True, False, True, True, False]


def test_the_latest_flag_is_on_the_newest_day_with_a_score(tmp_path):
    hours = make_tables(make_record(tmp_path / "live"))[0]["hours"]
    assert set(hours.loc[hours["latest_scored"], "day"]) == {pd.Timestamp("2026-10-27")}
    assert set(hours.loc[hours["tomorrow"], "day"]) == {pd.Timestamp("2026-10-28")}
    assert not (hours["latest_scored"] & hours["tomorrow"]).any() and (hours["latest_scored"] | hours["tomorrow"]).all()


def test_the_hours_tab_holds_only_the_two_days_the_cards_show(tmp_path):
    hours = make_tables(make_record(tmp_path / "live"))[0]["hours"]
    assert sorted(hours["day"].unique()) == [pd.Timestamp("2026-10-27"), pd.Timestamp("2026-10-28")]
    sizes = hours.groupby(["day", "player"]).size()
    assert sizes.loc[pd.Timestamp("2026-10-27")].to_dict() == {"gbm": 25, "naive": 25, "perfect": 24, "price": 25}
    assert sizes.loc[pd.Timestamp("2026-10-28")].to_dict() == {"gbm": 25, "naive": 25}


def test_tomorrows_rows_have_no_price_and_no_money(tmp_path):
    hours = make_tables(make_record(tmp_path / "live"))[0]["hours"]
    ahead = hours[hours["tomorrow"]]
    assert ahead["price"].isna().all() and ahead["cash"].isna().all()
    assert ahead["line_value"].notna().all() and ahead["output_mw"].notna().all()
    assert set(ahead["player"]) == {"gbm", "naive"}                     # nobody has perfect foresight of a day that has not happened


def test_the_forecasts_and_plans_in_the_sheet_are_the_ones_on_the_page(tmp_path):
    folder = make_record(tmp_path / "live")
    hours = make_tables(folder)[0]["hours"]
    for day in ("2026-10-27", "2026-10-28"):
        page, _ = live.read_day(live.day_file(folder, day))
        for name in ("gbm", "naive"):
            rows = hours[(hours["day"] == day) & (hours["player"] == name) & (hours["hour"] < 24)]
            assert rows["time"].tolist() == list(page.index) and rows["hour"].tolist() == list(range(24))
            assert np.allclose(rows["line_value"], page[name]) and np.allclose(rows["output_mw"], page[f"{name}_plan"])


def test_a_scored_day_shows_the_real_price_and_its_hours_add_up_to_the_scoreboard(tmp_path):
    tables, scores = make_tables(make_record(tmp_path / "live"))
    hours, day = tables["hours"], pd.Timestamp("2026-10-27")
    done = hours[hours["latest_scored"]]
    assert np.allclose(done.loc[(done["player"] == "price") & (done["hour"] < 24), "line_value"], real_day(day))
    assert (done.groupby("hour")["price"].nunique() == 1).all()         # every row of an hour carries the same real price
    for name in ("perfect", "gbm", "naive"):
        strip = done[(done["player"] == name) & done["on_strip"]]
        assert len(strip) == 24 and abs(strip["cash"].sum() - scores.loc[day, f"profit_{name}"]) < 1e-6
    best = done[(done["player"] == "perfect")]
    assert best["cash"].sum() >= done.loc[(done["player"] == "gbm") & done["on_strip"], "cash"].sum() - 1e-6


def test_every_line_reaches_the_end_of_the_day_and_no_strip_does(tmp_path):
    hours = make_tables(make_record(tmp_path / "live"))[0]["hours"]
    last, closing = hours[hours["hour"] == 23], hours[hours["hour"] == 24]
    assert closing["on_line"].all() and not closing["on_strip"].any()
    assert sorted(closing["player"].unique()) == ["gbm", "naive", "price"]
    merged = closing.merge(last, on=["day", "player"], suffixes=("", "_before"))
    assert len(merged) == len(closing) == 5
    assert (merged["line_value"] == merged["line_value_before"]).all() and (merged["time"] == merged["time_before"]).all()


def test_the_real_price_has_a_line_and_no_strip_and_perfect_foresight_a_strip_and_no_line(tmp_path):
    hours = make_tables(make_record(tmp_path / "live"))[0]["hours"]
    price, perfect = hours[hours["player"] == "price"], hours[hours["player"] == "perfect"]
    assert price["on_line"].all() and not price["on_strip"].any()
    assert (price[["action", "shade", "action_text"]] == "").all().all() and price[["output_mw", "cash"]].isna().all().all()
    assert perfect["on_strip"].all() and not perfect["on_line"].any() and perfect["line_value"].isna().all()
    assert set(hours["player_name"]) == {"Real price", "My model", "Same as last week", "Perfect foresight"}
    assert set(perfect["legend_name"]) == {"Perfect foresight, worked out afterwards"} and set(price["legend_name"]) == {"Real price"}


def test_the_shade_and_the_words_of_an_hour_follow_what_the_battery_does(tmp_path):
    hours = make_tables(make_record(tmp_path / "live"))[0]["hours"]
    strips = hours[hours["on_strip"]]
    assert set(strips["shade"]) == {"idle", "gbm buy", "gbm sell", "naive buy", "naive sell", "perfect buy", "perfect sell"}
    buying, selling, idle = strips[strips["action"] == pl.BUY], strips[strips["action"] == pl.SELL], strips[strips["action"] == pl.IDLE]
    assert (buying["output_mw"] < 0).all() and buying["action_text"].str.startswith("Buys ").all()
    assert (selling["output_mw"] > 0).all() and selling["action_text"].str.startswith("Sells ").all()
    assert (idle["output_mw"] == 0).all() and (idle["action_text"] == "Idle").all() and (idle["shade"] == "idle").all()
    assert strips["action_text"].str.fullmatch(r"Idle|(Buys|Sells) \d\.\d\d MW").all()


def test_a_shade_that_no_cell_has_is_named(tmp_path):
    hours = make_tables(make_record(tmp_path / "live"))[0]["hours"]
    assert sh.unseen_shades(hours) == []
    hours.loc[hours["shade"] == "naive sell", "shade"] = "idle"
    assert sh.unseen_shades(hours) == ["naive sell"]


def test_the_stamp_says_when_the_sheet_was_written_and_what_each_card_shows(tmp_path):
    stamp = make_tables(make_record(tmp_path / "live"))[0]["stamp"].iloc[0]
    assert stamp["written_at"] == pd.Timestamp("2026-10-27 10:20") and stamp["kind"] == "record" and stamp["written_days"] == 4
    assert stamp["as_of_text"] == "Data as of 27 October 2026, 10:20. Reread once a day from a Google Sheet."
    assert stamp["latest_text"] == ("Delivery day 27 October 2026. Forecast made on 26 October at 10:15, "
                                    "before the auction closed at 12:00. EUR per MWh.")
    assert stamp["tomorrow_text"] == "Delivery day 28 October 2026, forecast made on 27 October at 10:15. Not yet scored. EUR per MWh."


def test_a_forecast_made_after_the_close_is_called_late_in_words_too(tmp_path):
    folder = make_record(tmp_path / "live", written={"2026-10-24": "09:45:00", "2026-10-26": "12:30:00"}, scored=["2026-10-24", "2026-10-26"])
    stamp = make_tables(folder)[0]["stamp"].iloc[0]
    assert "Forecast made on 25 October at 12:30, after the auction closed at 12:00." in stamp["latest_text"]


def test_when_the_morning_was_missed_no_day_is_flagged_as_tomorrow(tmp_path):
    folder = make_record(tmp_path / "live", written={"2026-10-26": "10:15:00", "2026-10-27": "10:15:00"}, scored=["2026-10-26", "2026-10-27"])
    tables, scores = make_tables(folder)
    assert not tables["hours"]["tomorrow"].any() and tables["hours"]["latest_scored"].all()
    assert tables["stamp"].iloc[0]["tomorrow_text"] == "No forecast is waiting for its prices, so there is no plan to show."
    assert sh.faults(tables, scores) == []


def test_a_rehearsal_says_so_in_the_stamp_and_in_every_row(tmp_path):
    tables, _ = make_tables(make_record(tmp_path / "live"), kind=sh.REHEARSAL)
    stamp = tables["stamp"].iloc[0]
    assert stamp["kind"] == "rehearsal" and stamp["as_of_text"] == "Rehearsal data, written on 27 October 2026, 10:20. Not the live record."
    assert not tables["days"]["record"].any() and not tables["hours"]["record"].any()
    record, _ = make_tables(tmp_path / "live")
    assert record["days"]["record"].all() and record["hours"]["record"].all()


def test_an_empty_record_gives_three_tables_with_headings_and_no_days(tmp_path):
    (tmp_path / "live").mkdir()
    tables, scores = make_tables(tmp_path / "live")
    assert len(tables["days"]) == 0 and len(tables["hours"]) == 0 and len(tables["stamp"]) == 1
    assert tables["stamp"].iloc[0]["latest_text"] == "No day has been scored yet." and tables["stamp"].iloc[0]["written_days"] == 0
    assert sh.as_rows(tables["hours"]) == [[sh.heading(column) for column in tables["hours"].columns]]
    assert sh.faults(tables, scores) == []


def test_the_tables_of_a_whole_record_hold_together_and_a_broken_one_is_named(tmp_path):
    tables, scores = make_tables(make_record(tmp_path / "live"))
    assert sh.faults(tables, scores) == []

    pages, made, _ = sh.read_record(tmp_path / "live")
    revised = sh.build(pages, made, scores, real_day("2026-10-27") + 5.0, NOW)       # as if the prices had been changed after the day was scored
    assert any("not the ones the day was scored with" in fault for fault in sh.faults(revised, scores))

    broken = {name: table.copy() for name, table in tables.items()}
    broken["hours"]["latest_scored"] = broken["hours"]["tomorrow"]
    assert "the day flagged as the latest scored day is not the newest day with a score" in sh.faults(broken, scores)

    broken = {name: table.copy() for name, table in tables.items()}
    broken["hours"].loc[broken["hours"]["tomorrow"], "price"] = 50.0
    assert "the day still waiting for its prices has a price or money in the tab hours" in sh.faults(broken, scores)

    broken = {name: table.copy() for name, table in tables.items()}
    broken["days"] = broken["days"].drop(index=1)
    assert "the tab days does not have every day from the first to the last exactly once" in sh.faults(broken, scores)

    broken = {name: table.copy() for name, table in tables.items()}
    broken["hours"].loc[broken["hours"]["player"] == "gbm", "line_value"] = np.nan
    assert "a line of the tab hours has a blank hour" in sh.faults(broken, scores)


def test_a_day_whose_real_prices_are_not_all_in_stops_the_command(tmp_path):
    pages, made, scores = sh.read_record(make_record(tmp_path / "live"))
    with pytest.raises(AssertionError, match="not 24 whole hours"):
        sh.build(pages, made, scores, real_day("2026-10-27").iloc[:20], NOW)


def test_rows_for_the_sheet_are_plain_values_under_tidy_headings(tmp_path):
    tables, _ = make_tables(make_record(tmp_path / "live"))
    days, hours, stamp = (sh.as_rows(tables[name]) for name in sh.TABS)
    assert days[0][:6] == ["Delivery Date", "Made At", "Minutes To Spare", "Written", "On Time", "Mae Gbm"]
    assert hours[0][:5] == ["Time", "Day", "Hour", "Player", "Player Name"] and stamp[0][:3] == ["Written At", "Kind", "As Of Text"]
    assert days[1][:5] == ["2026-10-24", "2026-10-23 09:45:00", 135.0, True, True]
    assert days[2][:5] == ["2026-10-25", "", "", False, False]              # the missed morning: blanks, not the words NaT or nan
    assert hours[1][:4] == ["2026-10-27 00:00:00", "2026-10-27", 0, "price"]
    assert stamp[1][0] == "2026-10-27 10:20:00"
    for rows in (days, hours, stamp):
        assert all(type(value) in (str, int, float, bool) for row in rows for value in row)
        assert len({len(row) for row in rows}) == 1
        json.dumps(rows, allow_nan=False)                                   # what is sent to Google: no value it cannot carry


def test_writing_twice_leaves_the_same_sheet(tmp_path):
    tables, _ = make_tables(make_record(tmp_path / "live"))
    book = Book()
    lines = sh.write(book, tables)
    once = book.cells()
    assert lines == ["wrote 5 rows to the tab days", "wrote 149 rows to the tab hours", "wrote 1 row to the tab stamp"]
    assert sh.write(book, tables) == lines and book.cells() == once
    assert once["days"] == sh.as_rows(tables["days"]) and once["hours"] == sh.as_rows(tables["hours"])
    assert all(sheet.done == ["resize", "update"] * 2 for sheet in book.tabs.values())


def test_a_shorter_record_leaves_no_old_row_behind_and_a_longer_one_fits(tmp_path):
    long, _ = make_tables(make_record(tmp_path / "long"))
    short, _ = make_tables(make_record(tmp_path / "short", written={"2026-10-26": "10:15:00", "2026-10-27": "10:15:00"}, scored=["2026-10-26"]))
    book = Book()
    book.tabs["days"] = Tab(rows=2, cols=3)                                 # a tab far smaller than its table
    sh.write(book, long)
    assert book.cells()["days"] == sh.as_rows(long["days"])
    sh.write(book, short)
    assert book.cells() == {name: sh.as_rows(short[name]) for name in sh.TABS}


def test_away_from_github_nothing_is_written(tmp_path, monkeypatch):
    make_record(tmp_path / live.REHEARSAL)

    def never(environment):
        raise AssertionError("the sheet was opened")

    monkeypatch.chdir(tmp_path)
    said = []
    assert sh.run({}, NOW, fetch=real_day, opened=never, say=said.append) == "shown"
    assert said[0] == "note: read 4 written days, 3 of them scored, from data/live_rehearsal, which is the rehearsal"
    assert "note: Rehearsal data, written on 27 October 2026, 10:20. Not the live record." in said
    assert said[-2] == ("note: this is not the job on GitHub, so nothing was written. "
                        "It would have been 5 rows for the tab days, 149 rows for the tab hours, 1 row for the tab stamp")
    assert said[-1] == "note: to fill the sheet with this rehearsal once, run:  SHEET_REHEARSAL=write python -m src.live.sheet"


def test_on_github_the_record_is_written_and_marked_as_the_record(tmp_path, monkeypatch):
    make_record(tmp_path / live.RECORD)
    make_record(tmp_path / live.REHEARSAL, written={"2026-10-20": "10:00:00"}, scored=["2026-10-20"])     # must be left out
    done, said, book = run_in(tmp_path, monkeypatch, GITHUB)
    assert done == "written" and said[-1] == "saved the record in the Google Sheet: 4 written days, 3 of them scored"
    cells = book.cells()
    assert cells["stamp"][1][1] == "record" and len(cells["days"]) == 6 and len(cells["hours"]) == 150
    assert sh.holds_record(book)


def test_before_the_first_score_the_sheet_is_opened_and_left_as_it_is(tmp_path, monkeypatch):
    make_record(tmp_path / live.RECORD, written={"2026-10-28": "10:15:00"}, scored=[])
    opened = []

    def fetch(day):
        raise AssertionError("prices were fetched")

    monkeypatch.chdir(tmp_path)
    book, said = Book(), []
    done = sh.run(GITHUB, NOW, fetch=fetch, opened=lambda environment: opened.append(1) or book, say=said.append)
    assert done == "kept" and opened == [1] and all(sheet.done == [] for sheet in book.tabs.values())
    assert said == ["note: read 1 written day, 0 of them scored, from live, which is the record",
                    "note: no day has a score yet, so the Live tab would have a card with nothing in it. The sheet was opened and left as it is"]


def test_a_wrong_sheet_stops_the_command_before_anything_else(tmp_path, monkeypatch):
    make_record(tmp_path / live.RECORD)

    def refused(environment):
        raise PermissionError("the sheet could not be opened")

    def fetch(day):
        raise AssertionError("prices were fetched")

    monkeypatch.chdir(tmp_path)
    with pytest.raises(PermissionError):
        sh.run(GITHUB, NOW, fetch=fetch, opened=refused, say=lambda line: None)


def test_a_rehearsal_is_written_only_when_asked_and_never_over_the_record(tmp_path, monkeypatch):
    make_record(tmp_path / live.REHEARSAL)
    done, said, book = run_in(tmp_path, monkeypatch, {"SHEET_REHEARSAL": "write"})
    assert done == "written" and book.cells()["stamp"][1][1] == "rehearsal" and not sh.holds_record(book)
    assert said[-1] == "saved the rehearsal in the Google Sheet: 4 written days, 3 of them scored"
    assert all(row[-1] is False for row in book.cells()["days"][1:])        # the column record: no row of a rehearsal counts as live

    make_record(tmp_path / live.RECORD)
    done, _, book = run_in(tmp_path, monkeypatch, GITHUB, book=book)        # the first real morning writes over the rehearsal
    assert done == "written" and sh.holds_record(book)
    kept = book.cells()

    done, said, book = run_in(tmp_path, monkeypatch, {"SHEET_REHEARSAL": "write"}, book=book)
    assert done == "kept" and book.cells() == kept
    assert said[-1] == "note: the sheet holds the live record, and a rehearsal is never written over it. Nothing was written"


def test_the_key_is_read_from_its_text_or_from_its_file(tmp_path):
    key = {"type": "service_account", "client_email": "robot@example.iam.gserviceaccount.com"}
    (tmp_path / "key.json").write_text(json.dumps(key))
    assert sh.key_info({"GOOGLE_SERVICE_ACCOUNT": json.dumps(key)}) == key
    assert sh.key_info({"GOOGLE_SERVICE_ACCOUNT_FILE": str(tmp_path / "key.json")}) == key
    assert sh.key_info({"GOOGLE_SERVICE_ACCOUNT": json.dumps(key), "GOOGLE_SERVICE_ACCOUNT_FILE": "nowhere.json"}) == key
    with pytest.raises(AssertionError, match="neither GOOGLE_SERVICE_ACCOUNT nor GOOGLE_SERVICE_ACCOUNT_FILE is set"):
        sh.key_info({})
    with pytest.raises(AssertionError, match="LIVE_SHEET_ID is not set"):
        sh.open_book({"GOOGLE_SERVICE_ACCOUNT": json.dumps(key)})


def test_the_prices_asked_for_are_the_hours_of_that_one_day():
    class Client:
        """Stand-in for ENTSO-E: a price for every quarter of an hour, and a note of what was asked."""

        def query_day_ahead_prices(self, zone, start, end):
            self.asked = (zone, start, end)
            quarters = pd.date_range(start, end, freq="15min")
            return pd.Series(np.arange(len(quarters), dtype=float), index=quarters)

    for day, quarters in (("2026-10-27", 96), ("2026-10-25", 100), ("2026-03-29", 92)):    # an ordinary day, and the two days the clocks change
        client = Client()
        prices = sh.day_prices(client, pd.Timestamp(day))
        zone, start, end = client.asked
        midnight = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(TZ)
        assert zone == "NL" and start == pd.Timestamp(day, tz=TZ) and end == midnight - pd.Timedelta(minutes=15)
        assert len(pd.date_range(start, end, freq="15min")) == quarters
        assert list(prices.index) == list(pd.date_range(day, periods=24, freq="h")) and prices.notna().all()


def test_the_command_loads_only_what_the_morning_job_installs():
    code = "import sys, src.live.sheet; print(' '.join(sorted(sys.modules)))"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            cwd=Path(__file__).resolve().parents[1]).stdout.split()
    assert "src.live.sheet" in loaded and "src.live.daily" in loaded
    assert "src.report.tableau" not in loaded and "gspread" not in loaded and "entsoe" not in loaded
    heavy = {"matplotlib", "epftoolbox", "tensorflow", "statsmodels", "psycopg2"}       # in requirements.txt, and not in requirements-live.txt
    assert not heavy & {name.split(".")[0] for name in loaded}


def test_the_morning_job_installs_gspread_at_the_version_the_laptop_has():
    root = Path(__file__).resolve().parents[1]
    lines = {name: [line for line in (root / name).read_text().split() if line.lower().startswith("gspread==")]
             for name in ("requirements.txt", "requirements-live.txt")}
    assert len(lines["requirements-live.txt"]) == 1, "requirements-live.txt must name gspread once, on a line of its own"
    assert lines["requirements.txt"] == lines["requirements-live.txt"]