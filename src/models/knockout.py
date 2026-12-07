"""the knock-out test. Take each weather place away in turn, let the frozen model replay the test period without it, and measure how far its error rises.

Run with:  python -m src.models.knockout
"""
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

import src.backtest.replay as rp
import src.ingest.openmeteo as om
import src.models.gbm as gbm

POINTS = "config/weather_points.csv"          # the six places: name, role, latitude and longitude
SCORES = "reports/knockout_scores.csv"        # the result: one row per place
MODEL_SCORES = "reports/model_scores.csv"     # Step 6's saved error. The replay with nothing taken away must give it again
NOTHING = "nothing"                           # the name of the replay that takes no place away
AVERAGES = {"wind": ("wind_index", "wind_speed_100m"),         # the average each kind of place feeds,
            "sun": ("sun_index", "shortwave_radiation")}       # and the forecast it is an average of
CLOSE = 1e-6                                  # two errors closer than this are the same error
ALPHA = gbm.ALPHA                             # a rise counts as real when chance would explain it less often than this


def own_columns(place):
    """The three clues that come from one place alone."""
    return [f"{place}_{variable}" for variable in om.VARIABLES]


def without(table, points, place):
    """The clues as they would have been built without one place: its own columns are gone, and the average it fed is worked out again from the other places of its kind."""
    if place == NOTHING:
        return table
    kinds = points.set_index("name")["role"]
    assert place in kinds.index, f"{place} is not one of the places in {POINTS}: {list(kinds.index)}"
    average, variable = AVERAGES[kinds[place]]
    others = [f"{name}_{variable}" for name in kinds.index[(kinds == kinds[place]) & (kinds.index != place)]]
    assert others, f"{place} is the only {kinds[place]} place, so its average cannot be worked out without it"
    left = table.drop(columns=own_columns(place))
    left[average] = left[others].mean(axis=1, skipna=False)        # the column keeps its position, so the order of the clues is unchanged
    return left


def replay_without(table, points, place, days, settings, folder=rp.SAVED, every=0):
    """The frozen model's forecast for every test hour with one place taken away. Each day is kept on disk as it is made, and never worked out twice."""
    forecaster = gbm.saved_gbm(settings, tag=f"without_{place}", folder=folder)
    return rp.replay(without(table, points, place), days, forecaster, every=every)


def same_error(found, saved):
    """Whether the replay with nothing taken away gives the error Step 6 saved. If not, say so as a phrase."""
    if abs(found - saved) < CLOSE:
        return ""
    return (f"with nothing taken away the error is {found:.6f}, and {MODEL_SCORES} says {saved:.6f}. This replay is not Step 6's replay, "
            f"so the other six cannot be trusted. Check that features, {gbm.SETTINGS} and lightgbm are as they were in Step 6")


def score(forecasts, test=None):
    """One row per place, the largest rise first: the error without it, the rise over the full model in percent, how often chance alone would give a lead as large as the full model's, and its rank."""
    actual = forecasts[rp.TARGET]
    full = rp.mae(actual, forecasts[NOTHING])
    rows = {}
    for place in forecasts.columns.drop([rp.TARGET, NOTHING]):
        alone = rp.mae(actual, forecasts[place])
        p_value, _ = gbm.edge(forecasts, challenger=NOTHING, reference=place, test=test)
        rows[place] = {"mae_without": alone, "rise_percent": 100 * (alone / full - 1), "p_value": p_value}
    table = pd.DataFrame(rows).T.rename_axis("place")
    table["more_than_chance"] = table["p_value"] < ALPHA
    table = table.sort_values("rise_percent", ascending=False, kind="stable")
    table["rank"] = range(1, len(table) + 1)
    return table


def faults(table, points):
    """The ways the scores fail to be whole, as a list of phrases. An empty list means none."""
    found = []
    if sorted(table.index) != sorted(points["name"]):
        found.append(f"the scores do not hold each place of {POINTS} once")
    if table[["mae_without", "rise_percent", "p_value"]].isna().any().any():
        found.append("a score is blank")
    if list(table["rank"]) != list(range(1, len(table) + 1)) or not table["rise_percent"].is_monotonic_decreasing:
        found.append("the places are not ranked from the largest rise to the smallest")
    return found


def read_scores(path=SCORES):
    """The saved scores, one row per place, as the export reads them."""
    assert Path(path).exists(), f"{path} is missing. Run python -m src.models.knockout first"
    return pd.read_csv(path, index_col="place")


def main():
    load_dotenv()
    engine = create_engine(os.environ["DATABASE_URL"])
    features = rp.read_features(engine)
    points = pd.read_csv(POINTS)
    record = gbm.read_settings(gbm.SETTINGS)
    assert Path(MODEL_SCORES).exists(), f"{MODEL_SCORES} is missing. Run Step 6's command first"
    saved = float(pd.read_csv(MODEL_SCORES, index_col="forecast").loc["gbm", "mae"])
    needed = [name for place in points["name"] for name in own_columns(place)] + [average for average, _ in AVERAGES.values()]
    assert set(needed) <= set(features.columns), f"features has no column called: {sorted(set(needed) - set(features.columns))}"
    assert features.notna().all().all(), "blank values in features"
    assert (features.groupby(features.index.normalize()).size() == 24).all(), "a day in features does not have 24 rows"
    days = rp.days_from(features, rp.TEST_START)
    assert len(days) > 0, f"features has no days on or after {rp.TEST_START}"

    print(f"note: settings frozen in {gbm.SETTINGS}: {record['name']}. Nothing is tuned again")
    print(f"note: {len(points) + 1} replays of {len(days)} days, from {days[0].date()} to {days[-1].date()}. "
          f"Each is kept in {rp.SAVED} as it runs, so a run that is stopped picks up where it left off")
    forecasts = pd.DataFrame({rp.TARGET: features.loc[features.index >= days[0], rp.TARGET]})
    for count, place in enumerate([NOTHING, *points["name"]], start=1):
        print(f"replay {count} of {len(points) + 1}: without {place}")
        started = time.perf_counter()
        forecasts[place] = replay_without(features, points, place, days, record["settings"], every=100)
        minutes = (time.perf_counter() - started) / 60
        if place == NOTHING:                                       # checked before the six slow replays, not after them
            wrong = same_error(rp.mae(forecasts[rp.TARGET], forecasts[NOTHING]), saved)
            assert not wrong, wrong
            print(f"note: with nothing taken away the error is {saved:.3f}, as Step 6 saved it. That replay took {minutes:.1f} minutes")
    assert forecasts.notna().all().all(), "a forecast is blank"

    table = score(forecasts)
    wrong = faults(table, points)
    assert not wrong, "the knock-out scores do not hold together:\n  " + "\n  ".join(wrong)
    print(table.round(3).to_string())
    unsure = list(table.index[~table["more_than_chance"]])
    if unsure:
        print(f"note: the test of chance cannot tell the full model from the model without: {', '.join(unsure)}")
    print("note: this test describes the model. It must not steer it: no place is dropped because of these numbers")
    Path(SCORES).parent.mkdir(exist_ok=True)
    table.to_csv(SCORES)
    print(f"saved {SCORES} with {len(table)} places")


if __name__ == "__main__":
    main()