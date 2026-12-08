"""the live record in a Google Sheet. Each morning, after the forecast is committed, copy what the Live tab shows into a sheet that Tableau Public reads again about once a day.

Run with:  python -m src.live.sheet
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import src.dispatch.battery as bat
import src.dispatch.plans as pl
import src.features.build_features as bf
import src.live.daily as live

TZ = live.TZ                                  # the auction's clock, and the clock of every time in the sheet
TABS = ("days", "hours", "stamp")             # the three tabs of the sheet. They must exist before the first run
NAMES = {                                     # what the Live tab draws, and the name it gives each. The real price is no player, but it has a line like one
    "price": "Real price",
    "gbm": "My model",
    "naive": "Same as last week",
    "perfect": "Perfect foresight",
}
LEGEND = dict(NAMES, perfect="Perfect foresight, worked out afterwards")   # the same names as the tab's legend spells them
FORECASTS = ("gbm", "naive")                  # the two forecasts on each morning's page
SCORED = ("mae_gbm", "mae_naive", "hits_gbm", "hits_naive", "profit_perfect", "profit_gbm", "profit_naive")  # a scored day's marks
VERBS = {pl.BUY: "Buys", pl.SELL: "Sells"}    # how the hover box starts when a battery trades. An idle hour reads Idle
SHADES = ("idle", "perfect buy", "perfect sell", "gbm buy", "gbm sell", "naive buy", "naive sell")   # the seven shades a cell can take
DATES = ("delivery_date", "day")              # columns written as a date. Every other moment is written with its time
RECORD, REHEARSAL = "record", "rehearsal"     # what the sheet holds: the public record, or a rehearsal from a laptop
KEY = "GOOGLE_SERVICE_ACCOUNT"                # the robot account's key, as text: a secret on GitHub
KEY_FILE = "GOOGLE_SERVICE_ACCOUNT_FILE"      # or the path of the key file: a line in .env on a laptop
BOOK = "LIVE_SHEET_ID"                        # the id of the sheet, from its address
REHEARSE = "SHEET_REHEARSAL"                  # on a laptop the sheet is written only when this says write
NEAR = 0.01                                   # two amounts of money closer than this, in EUR, are the same amount


def read_record(folder):
    """A record as it stands in a folder: the page of each written day, the moment each was made, and the scoreboard."""
    pages, made = {}, {}
    for file in live.day_files(folder):
        pages[pd.Timestamp(file.stem)], made[pd.Timestamp(file.stem)] = live.read_day(file)
    return pages, pd.Series(made, dtype="object").rename_axis("delivery_date"), live.read_scores(folder)


def newest_scored(scores):
    """The newest day that has a score, or None before the first score."""
    return scores.index.max() if len(scores) else None


def still_waiting(pages, scores):
    """The newest written day, when it has no score yet: the day whose prices are still to come. None when every written day is scored."""
    newest = max(pages) if pages else None
    return None if newest is None or newest in scores.index else newest


def days_table(made, scores, kind=RECORD):
    """One row per day from the first live day to the last, as in the export's live.csv: when its forecast was made, the time it had to spare, and its marks once it has them. A morning with no forecast is a row too."""
    columns = ["delivery_date", "made_at", "minutes_to_spare", "written", "on_time", *SCORED, "status", "hours_to_spare", "dot_height", "record"]
    if made.empty:
        return pd.DataFrame(columns=columns)
    days = pd.date_range(made.index.min(), made.index.max(), freq="D", name="delivery_date")
    moment = pd.to_datetime(made, utc=True).reindex(days)
    close = pd.DatetimeIndex([live.auction_close(day).tz_convert("UTC") for day in days])
    spare = pd.Series(close - pd.DatetimeIndex(moment), index=days).dt.total_seconds() / 60
    table = pd.DataFrame({"made_at": moment.dt.tz_convert(TZ).dt.tz_localize(None), "minutes_to_spare": spare.round(2),
                          "written": moment.notna(), "on_time": spare > 0}, index=days)
    table = table.join(scores.reindex(columns=list(SCORED)))
    table["status"] = np.select([~table["written"], table["on_time"]], ["Missed", "On time"], "Late")
    table["hours_to_spare"] = (table["minutes_to_spare"] / 60).round(3)
    table["dot_height"] = table["hours_to_spare"].where(table["written"], 0.0)     # a missed morning is drawn on the line of the auction's close
    table["record"] = kind == RECORD                                               # False while the sheet holds a rehearsal
    return table.reset_index()[columns]


def player_hours(day, name, hours, line, price, output, wear):
    """The rows of one line or strip for one day: its 24 hours, and for a line a 25th row that repeats the last hour at 24:00, so that a stepped line reaches the end of the day."""
    on_line, on_strip = name != "perfect", name != "price"
    part = pd.DataFrame({"time": hours, "day": day, "hour": hours.hour, "player": name, "player_name": NAMES[name],
                         "legend_name": LEGEND[name], "on_line": on_line, "on_strip": on_strip,
                         "line_value": line, "price": price, "output_mw": output})
    part["action"] = pl.actions(output) if on_strip else ""
    part["shade"] = (name + " " + part["action"]).where(part["action"] != pl.IDLE, pl.IDLE) if on_strip else ""    # gbm buy, gbm sell, or idle for anyone
    moved = part["output_mw"].abs().map("{:.2f} MW".format)
    part["action_text"] = (part["action"].map(VERBS) + " " + moved).where(part["action"] != pl.IDLE, "Idle") if on_strip else ""
    part["cash"] = pl.cash(price, output, wear)                                    # blank until the day's real prices are in
    if not on_line:
        return part
    return pd.concat([part, part.iloc[[-1]].assign(hour=24, on_strip=False)])


def hours_table(pages, scores, real, battery=bat.BATTERY):
    """One row per hour of every line and strip on the two days the Live tab shows: the newest scored day, and the day still waiting for its prices. The scored day has the real price and perfect foresight, worked out afterwards from it. The waiting day has neither."""
    columns = ["time", "day", "hour", "player", "player_name", "legend_name", "on_line", "on_strip", "line_value", "price",
               "output_mw", "action", "shade", "action_text", "cash", "latest_scored", "tomorrow"]
    latest, waiting = newest_scored(scores), still_waiting(pages, scores)
    parts = []
    if latest is not None:
        page = pages[latest]
        price, blank = real.reindex(page.index).to_numpy(dtype=float), np.full(len(page), np.nan)
        assert np.isfinite(price).all(), f"the real prices for {latest.date()} are not 24 whole hours, so its card cannot be drawn"
        charge, discharge = bat.plan_battery(price, battery)
        parts.append(player_hours(latest, "price", page.index, price, price, blank, battery["wear"]))
        for name in FORECASTS:
            parts.append(player_hours(latest, name, page.index, page[name].to_numpy(dtype=float), price,
                                      page[f"{name}_plan"].to_numpy(dtype=float), battery["wear"]))
        parts.append(player_hours(latest, "perfect", page.index, blank, price, discharge - charge, battery["wear"]))
    if waiting is not None:
        page, blank = pages[waiting], np.full(len(pages[waiting]), np.nan)
        for name in FORECASTS:
            parts.append(player_hours(waiting, name, page.index, page[name].to_numpy(dtype=float), blank,
                                      page[f"{name}_plan"].to_numpy(dtype=float), battery["wear"]))
    if not parts:
        return pd.DataFrame(columns=columns)
    table = pd.concat(parts, ignore_index=True)
    table["latest_scored"], table["tomorrow"] = table["day"] == latest, table["day"] == waiting
    return table[columns]


def unseen_shades(hours):
    """The shades no cell of the table has. Tableau can only give a colour to a shade it has seen."""
    return [shade for shade in SHADES if shade not in set(hours["shade"])]


def in_words(day):
    """A day as the dashboard prints it: 24 November 2026."""
    return f"{day.day} {day:%B %Y}"


def stamp_table(made, scores, pages, now, kind=RECORD):
    """One row for the tab's small print: when the sheet was written, whether it holds the record or a rehearsal, and the sentence under each of the two cards that show one day."""
    now = pd.Timestamp(now).tz_convert(TZ)
    when = f"{in_words(now)}, {now:%H:%M}"
    as_of = (f"Data as of {when}. Reread once a day from a Google Sheet." if kind == RECORD else
             f"Rehearsal data, written on {when}. Not the live record.")
    latest, waiting = newest_scored(scores), still_waiting(pages, scores)
    latest_text, tomorrow_text = "No day has been scored yet.", "No forecast is waiting for its prices, so there is no plan to show."
    if latest is not None:
        moment = pd.Timestamp(made[latest]).tz_convert(TZ)
        side = "before" if moment < live.auction_close(latest) else "after"
        latest_text = (f"Delivery day {in_words(latest)}. Forecast made on {moment.day} {moment:%B} at {moment:%H:%M}, "
                       f"{side} the auction closed at {live.CLOSE_HOUR}:00. EUR per MWh.")
    if waiting is not None:
        moment = pd.Timestamp(made[waiting]).tz_convert(TZ)
        tomorrow_text = (f"Delivery day {in_words(waiting)}, forecast made on {moment.day} {moment:%B} at {moment:%H:%M}. "
                         f"Not yet scored. EUR per MWh.")
    return pd.DataFrame([{"written_at": now.tz_localize(None).floor("s"), "kind": kind, "as_of_text": as_of, "latest_text": latest_text,
                          "tomorrow_text": tomorrow_text, "written_days": len(made)}])


def build(pages, made, scores, real, now, kind=RECORD, battery=bat.BATTERY):
    """The three tables of the sheet, by the name of their tab."""
    hours = hours_table(pages, scores, real, battery)
    return {"days": days_table(made, scores, kind), "hours": hours.assign(record=kind == RECORD),
            "stamp": stamp_table(made, scores, pages, now, kind)}


def faults(tables, scores):
    """The ways the tables fail to hold together, as a list of phrases. An empty list means none."""
    days, hours = tables["days"], tables["hours"]
    found = []
    if days["delivery_date"].duplicated().any() or (len(days) and len(days) != (days["delivery_date"].max() - days["delivery_date"].min()).days + 1):
        found.append("the tab days does not have every day from the first to the last exactly once")
    newest = days.loc[days["profit_gbm"].notna(), "delivery_date"].max() if days["profit_gbm"].notna().any() else None
    flagged = hours.loc[hours["latest_scored"], "day"].iloc[0] if len(hours) and hours["latest_scored"].any() else None
    if flagged != newest:
        found.append("the day flagged as the latest scored day is not the newest day with a score")
    if len(hours) and hours.loc[hours["on_line"], "line_value"].isna().any():
        found.append("a line of the tab hours has a blank hour")
    if len(hours) and hours.loc[hours["tomorrow"], ["price", "cash"]].notna().any().any():
        found.append("the day still waiting for its prices has a price or money in the tab hours")
    if newest is not None and flagged == newest:
        strips = hours[hours["latest_scored"] & hours["on_strip"]]
        for name in ("perfect", *FORECASTS):
            earned, saved = strips.loc[strips["player"] == name, "cash"].sum(), scores.loc[newest, f"profit_{name}"]
            if abs(earned - saved) > NEAR:
                found.append(f"the hours of {name} on {newest.date()} add up to EUR {earned:,.2f}, and the scoreboard says EUR {saved:,.2f}. "
                             f"The real prices fetched now are not the ones the day was scored with")
    return found


def counted(table):
    """A table's size in words: 1 row, 149 rows."""
    return f"{len(table):,} {'row' if len(table) == 1 else 'rows'}"


def heading(column):
    """A column's name as the sheet's first row spells it: delivery_date becomes Delivery Date, the name Tableau gives the same column of a file."""
    return column.replace("_", " ").title()


def as_rows(table):
    """A table as the rows a sheet takes: the headings, then plain text, numbers and true or false. A moment becomes text the sheet reads as a date, and a blank becomes an empty cell."""
    rows = [[heading(column) for column in table.columns]]
    for record in table.itertuples(index=False):
        row = []
        for column, value in zip(table.columns, record):
            if value is None or (not isinstance(value, str) and pd.isna(value)):
                row.append("")
            elif isinstance(value, pd.Timestamp):
                row.append(f"{value:%Y-%m-%d}" if column in DATES else f"{value:%Y-%m-%d %H:%M:%S}")
            elif isinstance(value, (bool, np.bool_)):
                row.append(bool(value))
            elif isinstance(value, (int, np.integer)):
                row.append(int(value))
            elif isinstance(value, (float, np.floating)):
                row.append(round(float(value), 6))
            else:
                row.append(str(value))
        rows.append(row)
    return rows


def write(book, tables):
    """Cut each tab to the size of its table and write over every cell. A second run then leaves the same sheet, a bad morning is mended by the next, and no tab is empty in between. Returns one line per tab."""
    lines = []
    for name in TABS:
        rows = as_rows(tables[name])
        tab = book.worksheet(name)
        tab.resize(rows=len(rows), cols=len(rows[0]))
        tab.update(rows, "A1", raw=False)                                      # not raw: the sheet reads a date as a date and a number as a number
        lines.append(f"wrote {counted(tables[name])} to the tab {name}")
    return lines


def holds_record(book):
    """Whether the sheet's tab stamp says it holds the live record. A rehearsal is never written over that."""
    rows = book.worksheet("stamp").get_all_values()
    if len(rows) < 2 or heading("kind") not in rows[0]:
        return False
    return rows[1][rows[0].index(heading("kind"))] == RECORD


def key_info(environment):
    """The robot account's key: its text on GitHub, or the path of its file on a laptop."""
    if environment.get(KEY):
        return json.loads(environment[KEY])
    assert environment.get(KEY_FILE), f"neither {KEY} nor {KEY_FILE} is set, so the sheet cannot be opened"
    return json.loads(Path(environment[KEY_FILE]).expanduser().read_text())


def open_book(environment):
    """The sheet, opened as the robot account. Only Google's Sheets service is asked, and only for this one sheet."""
    import gspread

    assert environment.get(BOOK), f"{BOOK} is not set, so there is no sheet to open"
    client = gspread.service_account_from_dict(key_info(environment), scopes=["https://www.googleapis.com/auth/spreadsheets"])
    return client.open_by_key(environment[BOOK])


def day_prices(client, day):
    """The real prices of one delivery day, on the auction's grid, fetched with the function the morning's scoring uses."""
    return bf.to_grid(live.fetch_prices(client, day, pd.Timestamp(day) + pd.Timedelta(days=1)))[live.TARGET]


def real_prices(day):
    """The same, asked of ENTSO-E with the key the morning job uses."""
    from entsoe import EntsoePandasClient

    return day_prices(EntsoePandasClient(api_key=os.environ["ENTSOE_API_KEY"]), day)


def run(environment, now, fetch=real_prices, opened=open_book, say=print):
    """Read the record, build the three tables, check them, and write them to the sheet. On the job on GitHub that is the public record. On any other machine it is the rehearsal, written only when asked and never over the record. Returns what was done: written, kept or shown."""
    folder = live.record_folder(environment)
    kind = RECORD if folder == live.RECORD else REHEARSAL
    asked = kind == RECORD or environment.get(REHEARSE) == "write"
    book = opened(environment) if asked else None                              # first of all, so that a wrong key or a wrong sheet shows at once
    pages, made, scores = read_record(folder)
    say(f"note: read {len(made)} written {'day' if len(made) == 1 else 'days'}, {len(scores)} of them scored, from {folder}, which is the {kind}")
    if scores.empty:
        say("note: no day has a score yet, so the Live tab would have a card with nothing in it. "
            + ("The sheet was opened and left as it is" if asked else "Nothing would be written"))
        return "kept"
    tables = build(pages, made, scores, fetch(newest_scored(scores)), now, kind)
    wrong = faults(tables, scores)
    assert not wrong, "the tables for the sheet do not hold together:\n  " + "\n  ".join(wrong)
    stamp = tables["stamp"].iloc[0]
    for words in (stamp["as_of_text"], stamp["latest_text"], stamp["tomorrow_text"]):
        say(f"note: {words}")
    if unseen_shades(tables["hours"]):
        say(f"note: no cell on these two days is: {', '.join(unseen_shades(tables['hours']))}. On the day the Live tab is built, that shade cannot be given its colour")
    sizes = ", ".join(f"{counted(tables[name])} for the tab {name}" for name in TABS)
    if not asked:
        say(f"note: this is not the job on GitHub, so nothing was written. It would have been {sizes}")
        say(f"note: to fill the sheet with this rehearsal once, run:  {REHEARSE}=write python -m src.live.sheet")
        return "shown"
    if kind == REHEARSAL and holds_record(book):
        say("note: the sheet holds the live record, and a rehearsal is never written over it. Nothing was written")
        return "kept"
    for line in write(book, tables):
        say(line)
    say(f"saved the {kind} in the Google Sheet: {len(made)} written days, {len(scores)} of them scored")
    return "written"


def main():
    load_dotenv()
    run(os.environ, pd.Timestamp.now(tz=TZ))


if __name__ == "__main__":
    main()