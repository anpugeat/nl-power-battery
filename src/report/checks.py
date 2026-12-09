"""check the dashboard. From the files Tableau reads, work out every number the dashboard must show with its period on All, hold each against the write-up and the saved scores, and write them down as one sheet to tick off by eye.

Run with:  python -m src.report.checks
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

import src.report.tableau as tab
import src.report.writeup as wu

DATA = tab.OUT                                # the files Tableau reads, written by the export
FACTS = wu.FACTS                              # the write-up's crib sheet: every figure the README shows, by name
SHEET = "reports/dashboard_checks.md"         # the check sheet
TABLES = ("daily.csv", "hourly.csv", "ladder.csv", "builder.csv", "places.csv")    # the export's files that hold a number the sheet quotes
SAVED = {                                     # the saved scores the sheet is held against, and the command that writes each
    "ablation": ("reports/ablation_scores.csv", "python -m src.models.gbm (its first run)"),
    "builder": ("reports/builder_scores.csv", "python -m src.doe.builder"),
    "knockout": ("reports/knockout_scores.csv", "python -m src.models.knockout"),
}
NEEDS = {**{f"{DATA}/{name}": "python -m src.report.tableau" for name in TABLES},
         FACTS: "python -m src.report.writeup", **dict(SAVED.values())}             # every file the check reads
MINE, TEXTBOOK = "gbm", "lear"                # the two players the Overview's cards name
CARDS = {                                     # the Overview's three numbers: the figure's name in the write-up, the card, and how it is printed
    "capture": ("Share of the perfect profit", wu.share),
    "per_year": ("Profit a year", wu.euro),
    "rmae": ("Forecast error against same-as-last-week", wu.share),
}
OPENS_ON = {"storage_hours": 4, "efficiency_percent": 92, "fills": 1, "wear": 5}    # the battery Step 15 set the builder's controls to
ROW = re.compile(r"^\| (\w+) \| (.+) \|$")    # one figure in the crib sheet's table: its name, then its text
CLOSE = tab.CLOSE                             # two numbers closer than this are the same number
AGAIN = "Run python -m src.report.writeup, then python -m src.report.tableau, and then this command again"


def read_figures(path=FACTS):
    """The write-up's figures by name, each as the text the README prints."""
    found = dict(match.groups() for match in map(ROW.match, Path(path).read_text(encoding="utf-8").splitlines()) if match)
    found.pop("Name", None)                                        # the table's own heading
    return found


def read_tables(folder=DATA):
    """The export's files that hold a number the sheet quotes, by name, read as Tableau reads them."""
    return {name: pd.read_csv(Path(folder) / name) for name in TABLES}


def read_saved(folder="."):
    """The saved scores the sheet is held against, by name."""
    return {name: pd.read_csv(Path(folder) / path) for name, (path, _) in SAVED.items()}


def overview(daily, hourly, name):
    """A player's three numbers on the Overview with the period on All, each worked out as its Tableau formula works it out."""
    days, hours = daily[daily["player"] == name], hourly[hourly["player"] == name]
    return {"capture": days["profit"].sum() / days["profit_perfect"].sum(),
            "per_year": days["profit"].sum() / daily["day"].nunique() * 365,
            "rmae": hours["abs_error"].sum() / hours["abs_error_naive"].sum()}


def chosen_battery(builder, battery=OPENS_ON):
    """One battery's four rows of the builder's table, in the order of the bars."""
    rows = builder[(builder[list(battery)] == pd.Series(battery)).all(axis=1)]
    return rows.set_index("player").reindex(list(tab.PLAYERS))


def live_counts(folder=tab.LIVE):
    """The live record's counts: the calendar days from its first day to its last, the forecasts made in time, and the forecasts written."""
    table = tab.live_table(*tab.read_live(folder))
    return {"running": len(table), "on_time": int(table["on_time"].sum()), "written": int(table["written"].sum())}


def apart(shown, saved, slack=CLOSE):
    """Whether two columns of numbers differ in length, or anywhere by more than the slack."""
    shown, saved = np.asarray(shown, dtype=float), np.asarray(saved, dtype=float)
    return len(shown) != len(saved) or not np.allclose(shown, saved, rtol=0, atol=slack)


def faults(tables, figures, saved, live):
    """The ways the files Tableau reads fail to match the write-up and the saved scores, as a list of phrases. An empty list means none."""
    daily, hourly, builder, places = (tables[name] for name in ("daily.csv", "hourly.csv", "builder.csv", "places.csv"))
    found = []
    if str(daily["day"].nunique()) != figures.get("days"):
        found.append(f"daily.csv covers {daily['day'].nunique()} days, and {FACTS} says {figures.get('days')}")
    for name in (MINE, TEXTBOOK):
        for what, value in overview(daily, hourly, name).items():
            text, figure = CARDS[what][1](value), figures.get(f"{what}_{name}")
            if text != figure:
                found.append(f"{what}_{name} is {text} when worked out from {DATA}, and {figure} in {FACTS}")
    if apart(tables["ladder.csv"]["mae"], saved["ablation"]["mae"]):
        found.append(f"ladder.csv does not hold the errors of {SAVED['ablation'][0]}")
    played = chosen_battery(tab.builder_table(saved["builder"]))  # the saved runs, with their settings as the controls hold them
    if apart(chosen_battery(builder)["profit_a_year"], played["profit_a_year"]):
        found.append(f"builder.csv does not hold the profits of {SAVED['builder'][0]} for the battery the builder opens on")
    rises = saved["knockout"].set_index("place")["rise_percent"].rename(index=tab.PLACES)
    if apart(places["rise_percent"], rises.reindex(places["place"])):
        found.append(f"places.csv does not hold the rises of {SAVED['knockout'][0]}")
    if str(live["written"]) != figures.get("live_days"):
        found.append(f"{tab.LIVE}/ holds {live['written']} written days, and {FACTS} says {figures.get('live_days')}")
    return found


def sheet_rows(tables, live):
    """The check sheet's seven rows: the tab, the place on it, what must stand there, and what the command held it against."""
    daily, hourly, places = tables["daily.csv"], tables["hourly.csv"], tables["places.csv"]
    mine, textbook = overview(daily, hourly, MINE), overview(daily, hourly, TEXTBOOK)
    rows = [("Overview", card, f"{words(mine[what])}, and under it {tab.PLAYERS[TEXTBOOK]} {words(textbook[what])}",
             f"`{what}_{MINE}` and `{what}_{TEXTBOOK}` in {FACTS}") for what, (card, words) in CARDS.items()]
    rows.append(("Overview", "Days running live",
                 f"{live['running']}, and under it {live['on_time']} on time, {live['running'] - live['on_time']} missed",
                 f"`live_days` in {FACTS}, which counts the {live['written']} forecasts written. "
                 f"The card reads the Google Sheet, which can be a day or two behind {tab.LIVE}/"))
    rows.append(("Forecast", "The ladder's five bars, from the left",
                 ", ".join(f"{mae:.1f}" for mae in tables["ladder.csv"]["mae"]), SAVED["ablation"][0]))
    battery = chosen_battery(tables["builder.csv"])
    setting = "{storage_hours} hours, {efficiency_percent}%, {fills} fill a day and a wear of {wear}".format(**OPENS_ON)
    rows.append(("Battery", f"The builder's four bars, from the top, with the controls at {setting}",
                 "; ".join(f"{tab.PLAYERS[row.Index]} {wu.euro(row.profit_a_year)} · {wu.share(row.share_of_perfect)}"
                           for row in battery.itertuples()), SAVED["builder"][0]))
    rows.append(("Weather", "The six bars, from the top",
                 ", ".join(f"{row.place} {row.rise_percent:+.1f}%" for row in places.itertuples()), SAVED["knockout"][0]))
    return rows


def sheet(rows, figures):
    """The check sheet as a page: what to set, then one line of a table per row."""
    lines = ["# Check sheet for the dashboard", "",
             "Written by `python -m src.report.checks`. Do not edit this file: run the command again.", "",
             f"The files in `{DATA}` cover {figures['days']} test days, from {figures['first_day']} to {figures['last_day']}. "
             "Set Period to All on the dashboard. Each place below must then read as written here. "
             "The command has held every line against the file named at its end.", "",
             wu.table_row(["Tab", "Where", "Must read", "Held against"]), wu.table_row(["---"] * 4)]
    lines += [wu.table_row(row) for row in rows]
    return "\n".join(lines) + "\n"


def main():
    gaps = wu.missing(NEEDS)
    assert not gaps, "files are missing. Run the earlier commands first:\n  " + "\n  ".join(gaps)
    tables, figures, saved, live = read_tables(), read_figures(), read_saved(), live_counts()
    wrong = faults(tables, figures, saved, live)
    assert not wrong, "the files Tableau reads and the repository's results do not match:\n  " + "\n  ".join(wrong) + f"\n{AGAIN}"

    rows = sheet_rows(tables, live)
    print(f"note: the files in {DATA} cover {figures['days']} test days, from {figures['first_day']} to {figures['last_day']}")
    print(f"note: every number below matches {FACTS} and the saved scores. With Period on All, the dashboard must show:")
    for where, place, reads, _ in rows:
        print(f"{where}: {place}\n    {reads}")
    Path(SHEET).write_text(sheet(rows, figures), encoding="utf-8")
    print(f"saved {SHEET} with {len(rows)} lines to tick off")


if __name__ == "__main__":
    main()