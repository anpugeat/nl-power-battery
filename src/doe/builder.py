"""the battery builder. Play the game with every battery the dashboard lets a reader set, under all four players, and save what each one earns a year. Step 8's function does the playing, and the runs the two steps share must agree.

Run with:  python -m src.doe.builder
"""
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

import src.dispatch.battery as bat
import src.doe.whatif as wi

TARGET = bat.TARGET                           # the real price: every plan is paid at it
PLAYERS = tuple(bat.PLAYERS)                  # the four players, in Step 7's order
CEILING = "perfect"                           # the player that plans from the real prices, so no other can earn more
WEARS = tuple(float(stop) for stop in np.linspace(*wi.LEVELS["wear"], wi.STEPS))    # 0, 5, 10, 15 and 20: the slider's stops
CHOICES = {"duration": wi.LEVELS["duration"],          # each setting a reader can change, with the values on offer.
           "efficiency": wi.LEVELS["efficiency"],      # They are Step 8's two levels, and for wear the three stops between them too
           "wear": WEARS,
           "cycles": wi.LEVELS["cycles"]}
SAVED = wi.SAVED                              # Step 8's folder of played runs. The builder reads from it and adds to it
SHARED = "reports/whatif_runs.csv"            # Step 8's results. The runs the two steps share must agree with them
REPORT = "reports/builder_scores.csv"         # one row per run, kept in git
SLACK = bat.SLACK                             # rounding room for one day's profit, as in Step 7
CENT = 0.01                                   # two totals of money closer than this are the same total


def run_list(choices=CHOICES, players=PLAYERS):
    """Every battery under every player: one named row per run, with the battery's settings and the player."""
    rows = [{**dict(zip(choices, values)), "player": player}
            for values in itertools.product(*choices.values()) for player in players]
    names = [wi.name_of({**row, "forecast": row["player"]}) for row in rows]
    return pd.DataFrame(rows, index=pd.Index(names, name="run"))


def setting_of(run):
    """One run in the words Step 8's saved_play takes: the battery's settings, and the column of forecasts its player plans from."""
    return {**run.drop("player"), "forecast": bat.PLAYERS[run["player"]]}


def play_runs(forecasts, runs, folder=SAVED):
    """Every run on the same days. A run that Step 8 or an earlier start of this command played is read from disk. Returns the daily profits, one column per run."""
    daily = {}
    for number, (name, run) in enumerate(runs.iterrows(), start=1):
        print(f"  {number} of {len(runs)}: {name}")
        daily[name] = wi.saved_play(forecasts, setting_of(run), folder)
    return pd.DataFrame(daily)


def read_step8(path=SHARED):
    """Step 8's saved results: the days played and the money made, by run and calendar year."""
    return pd.read_csv(path, index_col=["run", "year"])[["days", "profit"]]


def faults(daily, step8, choices=CHOICES, players=PLAYERS, levels=wi.LEVELS):
    """The ways the runs fail to be the full set, to keep perfect foresight on top, or to agree with Step 8, as a list of phrases. An empty list means none."""
    runs = run_list(choices, players)
    if list(daily.columns) != list(runs.index):
        return [f"the grid has {len(runs)} runs and {daily.columns.nunique()} of them were played, or a run is there twice"]
    if daily.isna().any().any():
        return ["a daily profit is blank"]

    found = []
    for _, battery in runs.groupby(list(choices), sort=False):      # with one and the same battery, nobody beats the real prices
        top = battery.index[battery["player"] == CEILING][0]
        ahead = daily[battery.index.drop(top)].sub(daily[top], axis=0)
        if (ahead > SLACK).any().any():
            run = ahead.max().idxmax()
            found.append(f"{run} earned EUR {ahead[run].max():,.6f} more than {top} on {ahead[run].idxmax().date()}")

    both = [name for name in wi.design(levels).index if name in runs.index]         # the runs Step 8 played as well
    absent = [name for name in both if name not in step8.index.get_level_values("run")]
    if absent:
        return found + [f"{SHARED} lacks {len(absent)} of the {len(both)} runs the two steps share, such as {absent[0]}. "
                        "Rerun Step 8's command, python -m src.doe.whatif"]
    apart = []
    for (name, year), theirs in step8.loc[both].iterrows():
        mine = daily.loc[daily.index.year == year, name]
        if len(mine) != theirs["days"] or abs(mine.sum() - theirs["profit"]) > CENT:
            apart.append(f"{name} made EUR {mine.sum():,.2f} in {len(mine)} days of {year} here, and EUR {theirs['profit']:,.2f} "
                         f"in {theirs['days']:g} days in {SHARED}")
    if apart:
        found.append(f"{apart[0]} (runs and years that differ: {len(apart)}). Rerun Step 8's command, python -m src.doe.whatif")
    return found


def score_table(daily, choices=CHOICES, players=PLAYERS):
    """One row per run: its settings and player, the days played, the money made, the profit a year, and the share of what perfect foresight made with the same battery."""
    table = run_list(choices, players)
    table["days"], table["profit"] = len(daily), daily.sum()
    table["profit_a_year"] = daily.mean() * 365                     # the average day, times 365, as in the write-up
    best = table[table["player"] == CEILING].set_index(list(choices))["profit"]
    top = best.reindex(pd.MultiIndex.from_frame(table[list(choices)])).to_numpy()
    table["share_of_perfect"] = np.divide(table["profit"].to_numpy(), top, out=np.full(len(table), np.nan), where=top > CENT)
    return table


def report(daily, step8, path=REPORT):
    """Check the runs, score them, and only then write the scores. Returns the scores."""
    wrong = faults(daily, step8)
    assert not wrong, "the builder's runs do not hold together:\n  " + "\n  ".join(wrong)
    scores = score_table(daily)
    assert scores["share_of_perfect"].notna().all(), "perfect foresight earns nothing with one of the batteries, so there is no share to work out"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(path)
    return scores


def read_scores(path=REPORT):
    """The builder's saved scores, one row per run."""
    assert Path(path).exists(), f"{path} is missing. Run python -m src.doe.builder first"
    return pd.read_csv(path, index_col="run")


def main():
    load_dotenv()
    assert Path(SHARED).exists(), f"{SHARED} is missing. Run Step 8's command first, python -m src.doe.whatif"
    engine = create_engine(os.environ["DATABASE_URL"])
    forecasts = bat.read_forecasts(engine)
    needed = list(dict.fromkeys([TARGET, *bat.PLAYERS.values()]))
    assert set(needed) <= set(forecasts.columns), f"forecasts has no column called: {sorted(set(needed) - set(forecasts.columns))}"
    assert forecasts[needed].notna().all().all(), "blank values in forecasts"
    assert (forecasts.groupby(forecasts.index.normalize()).size() == 24).all(), "a day in forecasts does not have 24 rows"

    days = forecasts.index.normalize().unique()
    runs = run_list()
    kept = len(list(Path(SAVED).glob("*.csv")))
    print(f"note: {len(days)} days, from {days[0].date()} to {days[-1].date()}")
    print(f"note: {len(runs)} runs: {len(runs) // len(PLAYERS)} batteries, each under {len(PLAYERS)} players. "
          f"A run that {SAVED} already holds is read and not played again")
    daily = play_runs(forecasts, runs)
    print(f"note: {len(list(Path(SAVED).glob('*.csv'))) - kept} runs were played now, and the others were read from {SAVED}")

    scores = report(daily, read_step8())
    print(f"note: every battery is there once for each player, perfect foresight is never beaten, and the runs shared with "
          f"Step 8 agree with {SHARED}")
    free = scores[scores["wear"] == WEARS[0]].pivot(index=["duration", "efficiency", "cycles"], columns="player", values="profit_a_year")
    print(f"profit a year (EUR) at a wear of {WEARS[0]:g}:")
    print(free[list(PLAYERS)].round(0).to_string())
    print(f"saved {REPORT} with {len(scores)} runs over {len(days)} days")


if __name__ == "__main__":
    main()