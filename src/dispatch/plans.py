"""the hourly plans. Read the plan saved for every hour, prove that it is a plan the battery could carry out and that it earns the profit saved, and count what each player's battery did.

Run with:  python -m src.dispatch.plans
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect

import src.dispatch.battery as bat
import src.report.writeup as wu

PLANS = "battery_plans"                       # the table of hourly plans that Step 7's command saves
TARGET = bat.TARGET                           # the real price: every hour of a plan is paid at it
PLAYERS = tuple(bat.PLAYERS)                  # the four players, in Step 7's order
BUY, SELL, IDLE = "buy", "sell", "idle"       # what a battery does in an hour: one of these, and never two
SLACK = bat.SLACK                             # rounding room: an output or a difference smaller than this counts as zero
REPORT = "reports/plans_hours.csv"            # the count of what each player's battery did


def sides(output):
    """A plan's net output (MW) split back into the two amounts Step 7 planned: charge where it is negative, discharge where it is positive."""
    output = np.asarray(output, dtype=float)
    return np.clip(-output, 0, None), np.clip(output, 0, None)


def actions(output, slack=SLACK):
    """What the battery does in each hour: buy while its output is negative, sell while it is positive, idle at zero."""
    output = np.asarray(output, dtype=float)
    return np.select([output < -slack, output > slack], [BUY, SELL], default=IDLE)


def cash(prices, output, wear=0.0):
    """Euros earned (positive) or spent (negative) in each hour: the output at the real price, less wear. Over a day they add up to Step 7's settle."""
    prices, output = np.asarray(prices, dtype=float), np.asarray(output, dtype=float)
    return prices * output - wear * np.abs(output) + 0.0          # the + 0.0 makes an idle hour at a negative price read 0.0, not -0.0


def hours_table(plans, players=PLAYERS, battery=bat.BATTERY):
    """One row per hour and player: the real price, the net output (MW), what the battery does, and the euros it earns or spends."""
    hours, price = plans.index, plans[TARGET].to_numpy()
    parts = []
    for name in players:
        output = plans[name].to_numpy()
        parts.append(pd.DataFrame({"time": hours, "day": hours.normalize(), "hour": hours.hour, "player": name,
                                   "price": price, "output_mw": output, "action": actions(output),
                                   "cash": cash(price, output, battery["wear"])}))
    return pd.concat(parts).sort_values("time", kind="stable").reset_index(drop=True)


def replayed(table, players=PLAYERS):
    """Each player's profit on each day, worked out again from the hourly table: the day's cash, added up."""
    return table.groupby(["day", "player"])["cash"].sum().unstack("player")[list(players)]


def faults(plans, profits, players=PLAYERS, battery=bat.BATTERY):
    """The ways the saved plans fail to be the plans that earned the saved profits, as a list of phrases. An empty list means none."""
    needed = [TARGET, *players]
    absent = [name for name in needed if name not in plans.columns] + [name for name in players if name not in profits.columns]
    if absent:
        return [f"{PLANS} or battery_profits has no column called: {', '.join(absent)}. Rerun Step 7's command"]
    if plans[needed].isna().any().any():
        return [f"{PLANS} has a blank value. Rerun Step 7's command"]
    sizes = plans.groupby(plans.index.normalize()).size()
    if (sizes != 24).any():
        odd = sizes[sizes != 24]
        return [f"{odd.index[0].date()} has {odd.iloc[0]} hours in {PLANS}, where a day has 24"]
    if not sizes.index.equals(profits.index):
        return [f"{PLANS} has {len(sizes)} days and battery_profits has {len(profits)}, or the days differ. Rerun Step 7's command"]

    found = []
    for name in players:                                           # could the battery really carry out each day's plan?
        broken = {day: bat.broken_limits(*sides(hours[name].to_numpy()), battery)
                  for day, hours in plans.groupby(plans.index.normalize())}
        broken = {day: limits for day, limits in broken.items() if limits}
        if broken:
            day, limits = next(iter(broken.items()))
            found.append(f"the plan of {name} for {day.date()} {' and '.join(limits)}"
                         + (f", and {len(broken) - 1} more of its days break a limit too" if len(broken) > 1 else ""))
    again = replayed(hours_table(plans, players, battery), players)
    gap = (again - profits[list(players)]).abs()
    for name in players:                                           # does each day's plan earn the profit that was saved for it?
        if gap[name].max() > SLACK:
            day = gap[name].idxmax()
            found.append(f"{name} earned EUR {again.loc[day, name]:,.2f} on {day.date()} by its plan in {PLANS} and "
                         f"EUR {profits.loc[day, name]:,.2f} in battery_profits (days that differ: {(gap[name] > SLACK).sum()}). "
                         "Rerun Step 7's command")
    return found


def count_hours(table, players=PLAYERS, power=bat.BATTERY["power"], slack=SLACK):
    """One row per player: the hours spent buying, selling and idle, the hours at less than full power, the energy bought and sold, and the profit."""
    moved = table["output_mw"].abs()
    marks = pd.DataFrame({"player": table["player"],
                          "buy_hours": table["action"] == BUY,
                          "sell_hours": table["action"] == SELL,
                          "idle_hours": table["action"] == IDLE,
                          "part_hours": (table["action"] != IDLE) & (moved < power - slack),
                          "mwh_bought": moved.where(table["action"] == BUY, 0.0),      # hourly data, so MW for an hour is MWh
                          "mwh_sold": moved.where(table["action"] == SELL, 0.0),
                          "profit": table["cash"]})
    return marks.groupby("player").sum().loc[list(players)]


def report(plans, profits, path=REPORT):
    """Prove the plans, count the hours, and only then write the count. Returns the count."""
    wrong = faults(plans, profits)
    assert not wrong, "the saved plans are not the plans that earned the saved profits:\n  " + "\n  ".join(wrong)
    counts = count_hours(hours_table(plans))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(path, index_label="player")
    return counts


def read_plans(engine):
    """Read the hourly plans saved by Step 7, with delivery_time as the index."""
    assert inspect(engine).has_table(PLANS), f"the database has no table called {PLANS}. Run python -m src.dispatch.battery first"
    table = pd.read_sql_table(PLANS, engine, index_col="delivery_time")
    table.index = pd.to_datetime(table.index)
    return table.sort_index()


def main():
    load_dotenv()
    engine = create_engine(os.environ["DATABASE_URL"])
    plans = read_plans(engine)
    profits = wu.read_profits(engine)

    counts = report(plans, profits)
    days = profits.index
    traded = int(counts["buy_hours"].sum() + counts["sell_hours"].sum())
    print(f"note: {len(days)} days, from {days[0].date()} to {days[-1].date()}, and {len(plans) * len(PLAYERS):,} hours of plans "
          f"for {len(PLAYERS)} players")
    print(f"note: every plan stays inside the battery's limits, and every day's profit equals battery_profits to within EUR {SLACK:g}")
    print(f"note: in {int(counts['part_hours'].sum()):,} of the {traded:,} hours with a trade the battery ran at less than full power")
    print(counts.round({"mwh_bought": 1, "mwh_sold": 1, "profit": 0}).to_string())
    print(f"saved {REPORT} for {len(days)} days")


if __name__ == "__main__":
    main()