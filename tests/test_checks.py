from pathlib import Path

import pandas as pd
import pytest

import src.report.checks as chk
import src.report.tableau as tab
import src.report.writeup as wu

EMPTY = {"running": 0, "on_time": 0, "written": 0}     # a live record with no day yet
OTHER = {"storage_hours": 1, "efficiency_percent": 80, "fills": 1, "wear": 0}     # a battery the builder does not open on


def make_tables():
    """The export's five files in round numbers. Over two days perfect foresight earns 200 EUR, my model 160 and the textbook method 140, and my model's errors add up to half of same-as-last-week's."""
    profits = {"perfect": [100.0, 100.0], "gbm": [90.0, 70.0], "lear": [80.0, 60.0], "naive": [50.0, 50.0]}
    daily = pd.DataFrame([{"day": day, "player": name, "player_name": tab.PLAYERS[name], "profit": earned[spot], "profit_perfect": 100.0}
                          for spot, day in enumerate(["2025-03-01", "2025-03-02"]) for name, earned in profits.items()])
    errors = {"perfect": [None, None], "gbm": [5.0, 7.0], "lear": [9.0, 9.0], "naive": [10.0, 14.0]}
    hourly = pd.DataFrame([{"time": f"2025-03-01 0{spot}:00:00", "day": "2025-03-01", "player": name, "abs_error": off[spot],
                            "abs_error_naive": None if name == "perfect" else [10.0, 14.0][spot]}
                           for spot in range(2) for name, off in errors.items()])
    ladder = pd.DataFrame({"rung": range(1, 6), "clue": list(tab.RUNGS.values()), "mae": [40.0, 30.04, 29.96, 28.5, 20.26]})
    earned = {"perfect": (100000.0, 1.0), "gbm": (90000.4, 0.9), "lear": (85000.0, 0.85), "naive": (70000.0, 0.7)}
    builder = pd.DataFrame([{**battery, "player": name, "player_name": tab.PLAYERS[name],
                             "profit_a_year": profit / parts, "share_of_perfect": share}
                            for battery, parts in ((OTHER, 4), (chk.OPENS_ON, 1)) for name, (profit, share) in earned.items()])
    rises = {"de_coast": 2.36, "de_bilt": 1.18, "groningen": 0.82, "bavaria": 0.5, "sea_zeeland": -0.17, "sea_ijmuiden": -0.47}
    places = pd.DataFrame({"place": [tab.PLACES[name] for name in rises], "rise_percent": list(rises.values()), "rank": range(1, 7)})
    return {"daily.csv": daily, "hourly.csv": hourly, "ladder.csv": ladder, "builder.csv": builder, "places.csv": places}


def make_saved(tables):
    """The saved scores those files were made from, as the earlier steps write them: code names, and the builder's settings as numbers of their own kind."""
    built = tables["builder.csv"]
    codes = {name: code for code, name in tab.PLACES.items()}
    return {"ablation": pd.DataFrame({"clues": list(tab.RUNGS), "mae": tables["ladder.csv"]["mae"]}),
            "builder": pd.DataFrame({"duration": built["storage_hours"] * 1.0, "efficiency": built["efficiency_percent"] / 100,
                                     "wear": built["wear"] * 1.0, "cycles": built["fills"] * 1.0, "player": built["player"],
                                     "profit_a_year": built["profit_a_year"], "share_of_perfect": built["share_of_perfect"]}),
            "knockout": pd.DataFrame({"place": tables["places.csv"]["place"].map(codes), "rise_percent": tables["places.csv"]["rise_percent"]})}


def make_figures(**changes):
    """The figures the write-up prints for those two days, worked out by hand: 160 of 200 is 80%, and 160 EUR in 2 days is EUR 29,200 a year."""
    return {"days": "2", "first_day": "1 March 2025", "last_day": "2 March 2025", "capture_gbm": "80%", "capture_lear": "70%",
            "per_year_gbm": "EUR 29,200", "per_year_lear": "EUR 25,550", "rmae_gbm": "50%", "rmae_lear": "75%",
            "live_days": "0", **changes}


def write_project(folder, tables, saved, figures):
    """Lay the stand-ins out in a folder as the project keeps them: the export's files, the saved scores and the crib sheet."""
    for path in (chk.DATA, "reports", tab.LIVE):
        (folder / path).mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / chk.DATA / name, index=False)
    for name, table in saved.items():
        table.to_csv(folder / chk.SAVED[name][0], index=False)
    (folder / chk.FACTS).write_text(wu.facts_page(figures, ["A sentence."], "| What changes | Profit a year changes by |"), encoding="utf-8")


def test_the_figures_are_read_by_name_as_the_write_up_prints_them(tmp_path):
    texts = {"days": "688", "per_year_gbm": "EUR 78,701", "best_clue": "the weather forecast", "live_since": "not yet"}
    factors = "| What changes | Profit a year changes by |\n| --- | --- |\n| From 1 to 4 hours of storage | +EUR&nbsp;73,723 |"
    (tmp_path / "facts.md").write_text(wu.facts_page(texts, ["Over 688 test days | a sentence with a bar in it."], factors), encoding="utf-8")
    assert chk.read_figures(tmp_path / "facts.md") == texts            # no heading, no sentence, and no line of the what-if table


def test_the_overviews_numbers_are_worked_out_as_tableau_works_them_out():
    tables = make_tables()
    daily, hourly = tables["daily.csv"], tables["hourly.csv"]
    assert chk.overview(daily, hourly, "gbm") == {"capture": 0.8, "per_year": 29200.0, "rmae": 0.5}     # 160 of 200, 80 a day, 12 of 24
    assert chk.overview(daily, hourly, "lear") == {"capture": 0.7, "per_year": 25550.0, "rmae": 0.75}


def test_files_that_match_have_no_faults():
    tables = make_tables()
    assert chk.faults(tables, make_figures(), make_saved(tables), EMPTY) == []


def test_a_number_that_drifts_from_the_write_up_is_named_with_both_values():
    tables = make_tables()
    saved = make_saved(tables)
    assert chk.faults(tables, make_figures(capture_gbm="81%"), saved, EMPTY) == [
        "capture_gbm is 80% when worked out from tableau/data, and 81% in reports/writeup_facts.md"]

    tables["daily.csv"].loc[tables["daily.csv"]["player"] == "lear", "profit"] = [80.0, 70.0]    # a newer backtest than the write-up's
    found = chk.faults(tables, make_figures(), saved, EMPTY)
    assert found == ["capture_lear is 75% when worked out from tableau/data, and 70% in reports/writeup_facts.md",
                     "per_year_lear is EUR 27,375 when worked out from tableau/data, and EUR 25,550 in reports/writeup_facts.md"]

    found = chk.faults(make_tables(), make_figures(days="3"), saved, EMPTY)
    assert found == ["daily.csv covers 2 days, and reports/writeup_facts.md says 3"]


def test_a_file_the_export_left_behind_is_named():
    tables = make_tables()
    for name, column, row, file in (("ablation", "mae", 4, "ladder.csv"), ("knockout", "rise_percent", 0, "places.csv"),
                                    ("builder", "profit_a_year", 5, "builder.csv")):      # row 5 is my model with the battery the builder opens on
        saved = make_saved(tables)
        saved[name].loc[row, column] += 0.5
        found = chk.faults(tables, make_figures(), saved, EMPTY)
        assert len(found) == 1 and found[0].startswith(f"{file} does not hold"), found

    saved = make_saved(tables)
    saved["builder"].loc[1, "profit_a_year"] += 0.5                    # a battery the sheet does not quote
    assert chk.faults(tables, make_figures(), saved, EMPTY) == []
    assert chk.faults(tables, make_figures(), make_saved(tables), {"running": 4, "on_time": 3, "written": 3}) == [
        "live/ holds 3 written days, and reports/writeup_facts.md says 0"]


def test_the_sheet_prints_each_number_as_the_dashboard_prints_it():
    rows = chk.sheet_rows(make_tables(), EMPTY)
    assert [row[:3] for row in rows] == [
        ("Overview", "Share of the perfect profit", "80%, and under it Textbook method 70%"),
        ("Overview", "Profit a year", "EUR 29,200, and under it Textbook method EUR 25,550"),
        ("Overview", "Forecast error against same-as-last-week", "50%, and under it Textbook method 75%"),
        ("Overview", "Days running live", "0, and under it 0 on time, 0 missed"),
        ("Forecast", "The ladder's five bars, from the left", "40.0, 30.0, 30.0, 28.5, 20.3"),
        ("Battery", "The builder's four bars, from the top, with the controls at 4 hours, 92%, 1 fill a day and a wear of 5",
         "Perfect foresight EUR 100,000 · 100%; My model EUR 90,000 · 90%; Textbook method EUR 85,000 · 85%; Same as last week EUR 70,000 · 70%"),
        ("Weather", "The six bars, from the top", "Husum (German coast) +2.4%, De Bilt (Utrecht) +1.2%, Groningen +0.8%, "
         "Munich (Bavaria) +0.5%, North Sea off Zeeland -0.2%, North Sea off IJmuiden -0.5%")]
    assert [row[3] for row in rows[4:]] == ["reports/ablation_scores.csv", "reports/builder_scores.csv", "reports/knockout_scores.csv"]

    running = chk.sheet_rows(make_tables(), {"running": 12, "on_time": 10, "written": 11})[3]
    assert running[2] == "12, and under it 10 on time, 2 missed"      # calendar days, as the card counts them
    assert running[3].startswith("`live_days` in reports/writeup_facts.md, which counts the 11 forecasts written.")


def test_days_running_are_calendar_days_and_only_a_forecast_made_before_noon_is_on_time(tmp_path):
    assert chk.live_counts(tmp_path) == EMPTY
    for day, made_at in (("2026-12-10", "2026-12-09T09:05:00Z"),      # 10:05 in Amsterdam on the day before: in time
                         ("2026-12-12", "2026-12-11T11:30:00Z")):     # 12:30 in Amsterdam: written, but late. And 11 December has no file
        (tmp_path / f"{day}.csv").write_text(f"delivery_time,gbm,made_at\n{day} 00:00:00,50.0,{made_at}\n")
    assert chk.live_counts(tmp_path) == {"running": 3, "on_time": 1, "written": 2}


def test_the_command_writes_the_sheet_only_when_every_number_matches(tmp_path, monkeypatch, capsys):
    tables = make_tables()
    write_project(tmp_path, tables, make_saved(tables), make_figures())
    monkeypatch.chdir(tmp_path)
    chk.main()
    printed = capsys.readouterr().out.splitlines()
    assert printed[-1] == "saved reports/dashboard_checks.md with 7 lines to tick off"
    assert "    EUR 29,200, and under it Textbook method EUR 25,550" in printed
    page = Path(chk.SHEET).read_text(encoding="utf-8")
    assert page.count("\n| ") == 2 + 7 and "cover 2 test days, from 1 March 2025 to 2 March 2025" in page
    assert "| Overview | Profit a year | EUR 29,200, and under it Textbook method EUR 25,550 | `per_year_gbm` and `per_year_lear` in reports/writeup_facts.md |" in page

    write_project(tmp_path, tables, make_saved(tables), make_figures(rmae_gbm="48%"))     # the write-up has moved on, the export has not
    with pytest.raises(AssertionError, match="rmae_gbm is 50% .* and 48% .*\n.*src.report.writeup, then python -m src.report.tableau"):
        chk.main()
    assert Path(chk.SHEET).read_text(encoding="utf-8") == page         # the old sheet stands, untouched


def test_a_missing_file_stops_the_command_and_names_the_command_that_writes_it(tmp_path, monkeypatch):
    tables = make_tables()
    write_project(tmp_path, tables, make_saved(tables), make_figures())
    (tmp_path / "tableau/data/places.csv").unlink()
    (tmp_path / "reports/knockout_scores.csv").unlink()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(AssertionError) as stop:
        chk.main()
    assert "tableau/data/places.csv, written by python -m src.report.tableau" in str(stop.value)
    assert "reports/knockout_scores.csv, written by python -m src.models.knockout" in str(stop.value)
    assert not Path(chk.SHEET).exists()