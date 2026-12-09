"""the dashboard's data. Turn the saved results into the CSV files that Tableau reads: one row per player, every time in Amsterdam clock time, and every number checked against the results the README shows.

Run with:  python -m src.report.tableau
"""
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

import src.backtest.replay as rp
import src.dispatch.battery as bat
import src.dispatch.plans as pl
import src.doe.builder as bld
import src.ingest.market as mk
import src.ingest.openmeteo as om
import src.models.knockout as ko
import src.report.writeup as wu

OUT = "tableau/data"                          # where the CSV files go: written afresh on every run, and not in git
LIVE = wu.LIVE                                # Step 9's public record
TARGET = "price"                              # the column of forecasts that holds the real price
PLAYERS = {                                   # each player of Step 7, and the name the dashboard shows
    "perfect": "Perfect foresight",
    "gbm": "My model",
    "lear": "Textbook method",
    "naive": "Same as last week",
}
LINES = {**PLAYERS, "perfect": "Real price"}  # the same four on the hourly charts, where perfect foresight is the real price
FORECASTS = ("gbm", "lear", "naive")          # the players that are forecasts
BASELINE = "naive"                            # the forecast every error is measured against
WINDOW = 30                                   # a trend column looks back this many calendar days, the day itself included
RUNGS = {                                     # each rung of Step 6's ladder, and the words the dashboard prints under its bar
    "naive": "Same as last week",
    "lags": "Past prices",
    "+calendar": "+ calendar",
    "+load": "+ load forecast",
    "+weather": "+ weather forecast",
}
VERBS = {pl.BUY: "Buys", pl.SELL: "Sells"}    # how the hover box starts when a battery trades. An idle hour reads Idle
SETTINGS = {                                  # each setting of Step 15's builder, the column it gets, and what turns it into a whole number
    "duration": ("storage_hours", 1),
    "efficiency": ("efficiency_percent", 100),
    "cycles": ("fills", 1),
    "wear": ("wear", 1),
}
PLACES = {                                    # each weather place of Step 3, and the name the dashboard shows
    "sea_ijmuiden": "North Sea off IJmuiden",
    "sea_zeeland": "North Sea off Zeeland",
    "de_bilt": "De Bilt (Utrecht)",
    "groningen": "Groningen",
    "de_coast": "Husum (German coast)",
    "bavaria": "Munich (Bavaria)",
}
TZ = "Europe/Amsterdam"
CLOSE_HOUR = 12                               # bidding for a delivery day ends at this hour on the day before, as in Step 9
SCORED = ("mae_gbm", "mae_naive", "hits_gbm", "hits_naive", "profit_perfect", "profit_gbm", "profit_naive")  # a live day's marks
DATES = ("day", "month", "delivery_date", "day_year_before", "day_ten_years_before")   # columns written as a date. Every other moment is written with its time
CLOSE = 1e-6                                  # two averages closer than this are the same average
NEAR = 1e-3                                   # two rises closer than this, in percent, are the same rise


def hourly_table(forecasts):
    """One row per hour and player: what the player forecast, the real price, the error, and all three forecasts again for the hover box."""
    hours, price = forecasts.index, forecasts[TARGET]
    off = (forecasts[BASELINE] - price).abs()                  # how far off same-as-last-week was, for the error against it
    parts = []
    for name, label in LINES.items():
        seen = forecasts[TARGET if name == "perfect" else name]
        part = pd.DataFrame({"time": hours, "day": hours.normalize(), "month": hours.to_period("M").to_timestamp(),
                             "hour": hours.hour, "player": name, "player_name": label,
                             "forecast": seen.to_numpy(), "price": price.to_numpy()})
        marked = name in FORECASTS                             # the real price is not a forecast, so it has no error
        part["error"] = (seen - price).to_numpy() if marked else float("nan")
        part["abs_error"] = (seen - price).abs().to_numpy() if marked else float("nan")
        part["abs_error_naive"] = off.to_numpy() if marked else float("nan")
        for other in FORECASTS:
            part[f"forecast_{other}"] = forecasts[other].to_numpy()
        parts.append(part)
    return pd.concat(parts).sort_values("time", kind="stable").reset_index(drop=True)

def trends(profits, forecasts, window=WINDOW):
    """The three trend columns, each as a table of days by players, worked out over the `window` calendar days that end on each day."""
    span = f"{window}D"
    earned = profits[list(PLAYERS)].rolling(span).sum()
    played = profits[BASELINE].rolling(span).count()
    errors = forecasts[list(FORECASTS)].sub(forecasts[TARGET], axis=0).abs()
    off = errors.groupby(errors.index.normalize()).sum().reindex(profits.index).rolling(span).sum()
    found = {"capture_30d": earned.div(earned["perfect"], axis=0),         # the share of the perfect profit
             "per_year_30d": earned.div(played, axis=0) * 365,             # the average day played, times 365, as in the write-up
             "rmae_30d": off.div(off[BASELINE], axis=0).reindex(columns=list(PLAYERS))}   # the error against same-as-last-week's
    full = profits.index >= profits.index[0] + pd.Timedelta(days=window - 1)   # before this the window is not yet full
    return {name: table[full].reindex(profits.index) for name, table in found.items()}

def daily_table(profits, forecasts, window=WINDOW):
    """One row per test day and player: the day's profit, all four profits again for the hover box, and the trend columns."""
    trend = trends(profits, forecasts, window)
    parts = []
    for name, label in PLAYERS.items():
        part = pd.DataFrame({"day": profits.index, "player": name, "player_name": label, "profit": profits[name].to_numpy()})
        for other in PLAYERS:
            part[f"profit_{other}"] = profits[other].to_numpy()
        for column, table in trend.items():
            part[column] = table[name].to_numpy()
        parts.append(part)
    return pd.concat(parts).sort_values("day", kind="stable").reset_index(drop=True)

def ladder_table(ablation):
    """One row per rung of Step 6's ladder, in its order: the clue it adds, in the dashboard's words, and the error with it."""
    assert list(ablation.index) == list(RUNGS), "the ladder is not naive and the four rungs in order"
    kinds = ["baseline", *["step"] * (len(RUNGS) - 2), "model"]    # which colour the bar takes: green, grey or blue
    return pd.DataFrame({"rung": range(1, len(RUNGS) + 1), "clue": list(RUNGS.values()),
                         "mae": ablation["mae"].to_numpy(), "kind": kinds})

def plans_table(plans):
    """One row per hour and player: the real price, what the player's battery does in that hour, the shade its cell takes on the dashboard, the euros it earns or spends, and a few words for the hover box."""
    table = pl.hours_table(plans, players=tuple(PLAYERS))
    action, moved = table["action"], table["output_mw"].abs().map("{:.2f} MW".format)
    table["player_name"] = table["player"].map(PLAYERS)
    table["shade"] = (table["player"] + " " + action).where(action != pl.IDLE, pl.IDLE)     # gbm buy, gbm sell, or idle for anyone
    table["action_text"] = (action.map(VERBS) + " " + moved).where(action != pl.IDLE, "Idle")
    return table[["time", "day", "hour", "player", "player_name", "price", "output_mw", "action", "shade", "cash", "action_text"]]


def builder_table(built):
    """One row per battery of Step 15's builder and player: the four settings as the whole numbers the dashboard's controls hold, the profit a year, and the share of the perfect profit."""
    exact = pd.DataFrame({column: built[name] * times for name, (column, times) in SETTINGS.items()})
    assert ((exact - exact.round()).abs() <= CLOSE).all().all(), "a setting of the builder is not a whole number, so no control could match it"
    table = exact.round().astype(int)
    table["player"], table["player_name"] = built["player"], built["player"].map(PLAYERS)
    table["profit_a_year"], table["share_of_perfect"] = built["profit_a_year"], built["share_of_perfect"]
    return table.reset_index(drop=True)


def chance_words(rise, p_value, sure):
    """One sentence for the hover box: whether chance could explain a place's rise."""
    odds = "p below 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
    if rise <= 0:
        return f"The error did not rise without this place. Nothing here shows that the model needs it ({odds})"
    if sure:
        return f"The rise is more than chance would explain ({odds})"
    return f"A rise this small could be chance ({odds})"


def places_table(scores, points, full):
    """One row per weather place, the largest rise first: where it is, the model's error with all six places and without this one, the rise in percent, its rank, the size of its dot, and what the hover box says about chance."""
    where = points.set_index("name").loc[scores.index]
    return pd.DataFrame({"place": [PLACES[name] for name in scores.index], "latitude": where["lat"].to_numpy(),
                         "longitude": where["lon"].to_numpy(), "mae_full": full, "mae_without": scores["mae_without"].to_numpy(),
                         "rise_percent": scores["rise_percent"].to_numpy(), "rank": scores["rank"].to_numpy(),
                         "dot_size": scores["rise_percent"].clip(lower=0).to_numpy(),      # a dot cannot be smaller than nothing
                         "p_value": scores["p_value"].to_numpy(),
                         "chance": [chance_words(row.rise_percent, row.p_value, row.more_than_chance) for row in scores.itertuples()]})


def weather_table(seen, points):
    """One row per hour and place: the three forecasts the model was given for that hour, which were issued two days ahead. It is not the weather measured afterwards."""
    parts = [pd.DataFrame({"time": seen.index, "day": seen.index.normalize(), "place": PLACES[name],
                           **{variable: seen[f"{name}_{variable}"].to_numpy() for variable in om.VARIABLES}})
             for name in points["name"]]
    return pd.concat(parts).sort_values("time", kind="stable").reset_index(drop=True)


def auction_close(days):
    """The moment bidding for each delivery day ends: 12:00 Amsterdam time on the day before. Step 9 marks a day by the same rule."""
    return (pd.DatetimeIndex(days) - pd.Timedelta(days=1) + pd.Timedelta(hours=CLOSE_HOUR)).tz_localize(TZ)


def read_live(folder=LIVE):
    """Step 9's record as it stands: the moment each written day was made, and the scoreboard. Both are empty before the first day."""
    base = Path(folder)
    files = sorted(base.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9].csv"))
    made = pd.Series([pd.read_csv(file, usecols=["made_at"])["made_at"].iloc[0] for file in files],
                     index=pd.DatetimeIndex([file.stem for file in files], name="delivery_date"), dtype="object")
    path = base / "scores.csv"
    if not path.exists():
        return made, pd.DataFrame(index=pd.DatetimeIndex([], name="delivery_date"))
    return made, pd.read_csv(path, index_col="delivery_date", parse_dates=True)


def live_table(made, scores):
    """One row per day from the first live day to the last: when its forecast was made, the minutes it had to spare, and its marks once it has them. A morning with no forecast is a row too."""
    if made.empty:
        return pd.DataFrame(columns=["delivery_date", "made_at", "minutes_to_spare", "written", "on_time", *SCORED])
    days = pd.date_range(made.index.min(), made.index.max(), freq="D", name="delivery_date")
    moment = pd.to_datetime(made, utc=True).reindex(days)
    spare = pd.Series(auction_close(days).tz_convert("UTC") - pd.DatetimeIndex(moment), index=days).dt.total_seconds() / 60
    table = pd.DataFrame({"made_at": moment.dt.tz_convert(TZ).dt.tz_localize(None), "minutes_to_spare": spare.round(2),
                          "written": moment.notna(), "on_time": spare > 0}, index=days)
    return table.join(scores.reindex(columns=list(SCORED))).reset_index()

def faults(tables, results, scores):
    """The ways the tables fail to match the saved results, as a list of phrases. An empty list means none."""
    daily, hourly, live, plans = tables["daily.csv"], tables["hourly.csv"], tables["live.csv"], tables["plans.csv"]
    builder, built = tables["builder.csv"], results["builder"]
    found = []
    if daily.duplicated(["day", "player"]).any() or (daily.groupby("day")["player"].nunique() != len(PLAYERS)).any():
        found.append("daily.csv does not have each day once for each player")
    if daily["profit"].isna().any():
        found.append("daily.csv has a blank profit")
    for name in PLAYERS:
        total, saved = daily.loc[daily["player"] == name, "profit"].sum(), results["battery"].loc[name, "profit"]
        if abs(total - saved) > wu.SLACK:
            found.append(f"{name} earned EUR {total:,.2f} in daily.csv and EUR {saved:,.2f} in reports/battery_scores.csv. "
                         "Rerun Step 7's command")
    if hourly.duplicated(["time", "player"]).any() or (hourly.groupby(["day", "player"]).size() != 24).any():
        found.append("hourly.csv does not have 24 hours for each day and player")
    if set(hourly["day"]) != set(daily["day"]):
        found.append("hourly.csv and daily.csv do not cover the same days. Rerun Step 7's command")
    for name in FORECASTS:
        error, saved = hourly.loc[hourly["player"] == name, "abs_error"].mean(), results["model"].loc[name, "mae"]
        if abs(error - saved) > CLOSE:
            found.append(f"{name} has an average error of {error:.3f} in hourly.csv and {saved:.3f} in reports/model_scores.csv. "
                         "Rerun Step 6's command, then Step 7's")
    if plans.duplicated(["time", "player"]).any() or (plans.groupby(["day", "player"]).size() != 24).any():
        found.append("plans.csv does not have 24 hours for each day and player")
    if set(plans["day"]) != set(daily["day"]):
        found.append("plans.csv and daily.csv do not cover the same days. Rerun Step 7's command")
    earned = plans.groupby(["day", "player"])["cash"].sum()
    saved = daily.drop_duplicates(["day", "player"]).set_index(["day", "player"])["profit"].reindex(earned.index)
    apart = (earned - saved).abs()
    if (apart > CLOSE).any():                                      # a day's cells must add up to that day's profit on the other tabs
        day, name = apart.idxmax()
        found.append(f"{name} earned EUR {earned[day, name]:,.2f} on {day.date()} in plans.csv and EUR {saved[day, name]:,.2f} "
                     f"in daily.csv (days and players that differ: {(apart > CLOSE).sum()}). Rerun Step 7's command")
    for name in PLAYERS:
        total, saved_total = plans.loc[plans["player"] == name, "cash"].sum(), results["battery"].loc[name, "profit"]
        if abs(total - saved_total) > wu.SLACK:
            found.append(f"{name} earned EUR {total:,.2f} in plans.csv and EUR {saved_total:,.2f} in reports/battery_scores.csv. "
                         "Rerun Step 7's command")
    paid = plans.drop_duplicates("time").set_index("time")["price"]
    real = hourly.drop_duplicates("time").set_index("time")["price"].reindex(paid.index)
    if not ((paid - real).abs() <= CLOSE).all():
        found.append("plans.csv and hourly.csv do not hold the same real price for every hour. Rerun Step 7's command")
    settings = [column for column, _ in SETTINGS.values()]
    if builder.duplicated([*settings, "player"]).any() or (builder.groupby(settings)["player"].nunique() != len(PLAYERS)).any():
        found.append("builder.csv does not have each battery once for each player")
    if builder[["profit_a_year", "share_of_perfect"]].isna().any().any():
        found.append("builder.csv has a blank profit or a blank share")
    top = builder.loc[builder["player"] == "perfect", "share_of_perfect"]
    if ((top - 1).abs() > CLOSE).any() or (builder["share_of_perfect"] > 1 + CLOSE).any():
        found.append("builder.csv has a share above 100%, or perfect foresight at another share than 100%")
    if (built["days"] != daily["day"].nunique()).any():
        found.append(f"the builder played {built['days'].iloc[0]} days and daily.csv has {daily['day'].nunique()}. "
                     "Rerun python -m src.doe.builder")
    alike = built[(built["player"] == "perfect") & (built["wear"] == bat.BATTERY["wear"])
                  & (built["cycles"] == bat.BATTERY["max_cycles"])]["profit"]      # the README's battery, but for storage and efficiency
    saved = results["battery"].loc["perfect", "profit"]
    if not alike.min() - wu.SLACK <= saved <= alike.max() + wu.SLACK:  # those two lie between the builder's choices, so its profit must too
        found.append(f"perfect foresight earned EUR {saved:,.2f} in reports/battery_scores.csv, which is not between the "
                     f"EUR {alike.min():,.2f} and the EUR {alike.max():,.2f} of the builder's smallest and largest battery. "
                     "Rerun python -m src.doe.builder")
    marked = live.set_index("delivery_date").reindex(scores.index)
    if len(scores) and not (marked["written"].eq(True) & marked["on_time"].eq(scores["on_time"])).all():
        found.append(f"{LIVE}/scores.csv marks a day that has no file, or disagrees with a file about whether it was on time")
    return found + market_faults(tables, results) + weather_faults(tables, results)


def market_faults(tables, results):
    """The ways the Market tab's three tables fail to match the stored prices and CBS's figures, as a list of phrases. An empty list means none."""
    shown, months, made = tables["price_days.csv"], tables["price_months.csv"], tables["generation.csv"]
    hourly, (daily, old, mix) = tables["hourly.csv"], results["market"]
    found = []
    days = shown["day"].drop_duplicates()
    if (shown.groupby("day")["hour"].nunique() != 24).any() or len(shown) != 24 * len(days) or shown["price"].isna().any():
        found.append("price_days.csv does not have 24 prices for each day")
    if set(days) != set(daily.index[daily.index >= pd.Timestamp(mk.FIRST_SHOWN)]):     # a day ENTSO-E has no prices for is in neither
        found.append("price_days.csv does not hold the very days of prices_daily, from the first day shown to the last")
    for name, back in (("year_before", mk.YEAR_BACK), ("ten_years_before", mk.TEN_YEARS_BACK)):
        then, price = shown[f"day_{name}"], shown[f"price_{name}"]
        if not ((shown["day"] - then).dropna().dt.days == back).all() or (then.isna() != price.isna()).any():
            found.append(f"price_days.csv has a day {name.replace('_', ' ')} that is not {back} days back, or a price without its day")
    if old.index[-1] < daily.index[-1] - pd.Timedelta(days=mk.TEN_YEARS_BACK):
        found.append(f"the older prices stop on {old.index[-1].date()}, before the day ten years before the last stored day. "
                     "Rerun python -m src.ingest.market")
    real = hourly.drop_duplicates("time").set_index(["day", "hour"])["price"]
    alike = (shown.set_index(["day", "hour"])["price"].reindex(real.index) - real).abs() <= CLOSE
    if not alike.all():                                            # the Market tab and the Forecast tab must show one price for one hour
        found.append(f"price_days.csv and hourly.csv do not hold the same real price for every hour of the test days "
                     f"(hours that differ or are missing: {(~alike).sum()}). prices_daily is not the table the forecasts were made from")
    if months["month"].duplicated().any() or not months["full_month"].iloc[:-1].all() or not months["month"].isin(days).all():
        found.append("price_months.csv has a month twice, a month that is not complete before its last month, or a month whose "
                     "first day is not in price_days.csv")
    mean = shown.groupby(shown["day"].dt.to_period("M").dt.to_timestamp())["price"].mean().reindex(months["month"])
    if not (abs(mean.to_numpy() - months["price_mean"].to_numpy()) <= CLOSE).all():
        found.append("price_months.csv has an average that is not the average of that month's prices in price_days.csv")
    if made.duplicated(["month", "source"]).any() or (made.groupby("month")["source"].nunique() != len(mk.ORDER)).any():
        found.append("generation.csv does not have each month once for each of the nine sources")
    if (made["twh_full_year"].notna() == made["twh_part_year"].notna()).any():
        found.append("generation.csv has a month that counts in a full year and in a part year, or in neither")
    total = made.groupby("month")["twh"].sum() * 1000
    if not ((total - mix["total"].reindex(total.index)).abs() <= mk.ROUNDING).all():
        found.append("generation.csv does not add up to CBS's own total in every month. Rerun python -m src.ingest.market")
    if abs(made[made["this_year_so_far"]].drop_duplicates("source")["percent_so_far"].sum() - 100) > CLOSE:
        found.append("the percentages of the latest year in generation.csv do not add up to 100")
    return found


def weather_faults(tables, results):
    """The ways the Weather tab's two tables fail to match the knock-out's scores and the clues the model was given, as a list of phrases. An empty list means none."""
    places, weather, hourly = tables["places.csv"], tables["weather.csv"], tables["hourly.csv"]
    scores, points, features = results["weather"]
    full = results["model"].loc["gbm", "mae"]
    found = []
    if sorted(places["place"]) != sorted(PLACES.values()) or list(places["rank"]) != list(range(1, len(PLACES) + 1)):
        found.append("places.csv does not hold the six places once each, ranked 1 to 6")
    if not ((100 * (places["mae_without"] / full - 1) - places["rise_percent"]).abs() <= NEAR).all():
        found.append("places.csv has a rise that is not measured against the model's saved error. Rerun python -m src.models.knockout")
    if not places["rise_percent"].is_monotonic_decreasing or (places["dot_size"] < 0).any():
        found.append("places.csv is not in order of rise, or has a dot smaller than nothing")
    hours = hourly["time"].drop_duplicates().reset_index(drop=True)
    whole = weather[list(om.VARIABLES)].notna().all().all() and weather["place"].nunique() == len(PLACES)
    if not whole or not all(part["time"].reset_index(drop=True).equals(hours) for _, part in weather.groupby("place")):
        found.append("weather.csv does not hold every hour of the test days once for each of the six places, with no blanks. "
                     "features is not the table the forecasts were made from")
    else:
        seen = features.reindex(pd.DatetimeIndex(hours))
        apart = max(abs(weather.loc[weather["place"] == PLACES[name], variable].mean() - seen[f"{name}_{variable}"].mean())
                    for name in points["name"] for variable in om.VARIABLES)
        if apart > CLOSE:
            found.append("weather.csv does not hold the forecasts that features holds for each place")
    return found


def as_text(table):
    """The table with its moments as text that Tableau reads without being told: 2026-03-14 for a day, 2026-03-14 13:00:00 for a time."""
    out = table.copy()
    for column in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = out[column].dt.strftime("%Y-%m-%d" if column in DATES else "%Y-%m-%d %H:%M:%S")
    return out


def save(tables, folder=OUT):
    """Write each table as a CSV file with no index column, making the folder when it is missing. Returns one line per file."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    lines = []
    for name, table in tables.items():
        as_text(table).to_csv(Path(folder) / name, index=False, lineterminator="\n")
        lines.append(f"saved {Path(folder) / name} with {len(table):,} rows")
    return lines


def export(results, profits, forecasts, plans, made, scores, folder=OUT):
    """Build the eleven tables, check them against the saved results, and only then write them. Returns one line per file."""
    daily, old, mix = results["market"]
    knocked, points, features = results["weather"]
    tables = {"daily.csv": daily_table(profits, forecasts), "hourly.csv": hourly_table(forecasts),
              "ladder.csv": ladder_table(results["ablation"]), "live.csv": live_table(made, scores),
              "plans.csv": plans_table(plans), "builder.csv": builder_table(results["builder"]),
              "price_days.csv": mk.price_days(daily, old), "price_months.csv": mk.price_months(daily),
              "generation.csv": mk.generation_table(mix),
              "places.csv": places_table(knocked, points, results["model"].loc["gbm", "mae"]),
              "weather.csv": weather_table(features.reindex(forecasts.index), points)}
    wrong = faults(tables, results, scores)
    assert not wrong, "the export does not match the saved results:\n  " + "\n  ".join(wrong)
    return save(tables, folder)

def main():
    load_dotenv()
    gaps = wu.missing()
    assert not gaps, "results are missing. Run the earlier commands first:\n  " + "\n  ".join(gaps)
    engine = create_engine(os.environ["DATABASE_URL"])
    results = wu.read_results()
    profits = wu.read_profits(engine)
    wrong = wu.disagreements(results, profits)
    assert not wrong, "the saved results do not belong together:\n  " + "\n  ".join(wrong)
    results["builder"] = bld.read_scores()                         # Step 15's results join the others here, for the export alone
    results["market"] = mk.read_tables(engine)                     # and so do Step 16's prices and mix
    results["weather"] = (ko.read_scores(), pd.read_csv(ko.POINTS), rp.read_features(engine))      # and Step 17's scores, places and clues
    forecasts = bat.read_forecasts(engine)
    needed = [TARGET, *FORECASTS]
    assert set(needed) <= set(forecasts.columns), f"forecasts has no column called: {sorted(set(needed) - set(forecasts.columns))}"
    assert forecasts[needed].notna().all().all(), "blank values in forecasts"
    assert (forecasts.groupby(forecasts.index.normalize()).size() == 24).all(), "a day in forecasts does not have 24 rows"
    plans = pl.read_plans(engine)
    wrong = pl.faults(plans, profits)
    assert not wrong, "the saved plans are not the plans that earned the saved profits:\n  " + "\n  ".join(wrong)
    made, scores = read_live()

    print(f"note: {len(profits)} test days, from {profits.index[0].date()} to {profits.index[-1].date()}")
    print(f"note: the builder has {len(results['builder']) // len(PLAYERS)} batteries, each under {len(PLAYERS)} players")
    daily, old, mix = results["market"]
    print(f"note: the Market tab has prices to {daily.index[-1].date()}, older prices from {old.index[0].date()} to {old.index[-1].date()}, "
          f"and CBS's mix to {mix.index[-1]:%B %Y}")
    knocked = results["weather"][0]
    print(f"note: the knock-out ranks {PLACES[knocked.index[0]]} first, with a rise of {knocked['rise_percent'].iloc[0]:.1f}%")
    if len(made):
        print(f"note: the live record in {LIVE}/ has {len(made)} days, from {made.index[0].date()} to {made.index[-1].date()}, "
              f"and {len(scores)} of them are marked")
    else:
        print(f"note: no live record in {LIVE}/ yet, so live.csv has its headings and no rows")
    for line in export(results, profits, forecasts, plans, made, scores):
        print(line)


if __name__ == "__main__":
    main()