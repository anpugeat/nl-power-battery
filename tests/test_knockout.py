import numpy as np
import pandas as pd
import pytest

import src.backtest.replay as rp
import src.ingest.openmeteo as om
import src.models.gbm as gbm
import src.models.knockout as ko

FAST = {"n_estimators": 20, "num_leaves": 7, "objective": "l1"}        # a small model, so the tests stay quick
DAYS = pd.date_range("2025-01-01", "2025-01-08", freq="D")              # the delivery days the tests replay


def make_points():
    """A stand-in for config/weather_points.csv: the six places, four that feed the wind average and two that feed the sun average."""
    return pd.DataFrame({"name": ["sea_ijmuiden", "sea_zeeland", "de_bilt", "groningen", "de_coast", "bavaria"],
                         "role": ["wind", "wind", "sun", "wind", "wind", "sun"],
                         "lat": [52.6, 51.7, 52.1, 53.2, 54.5, 48.1], "lon": [4.0, 3.0, 5.2, 6.6, 9.0, 11.6]})


def make_features(start="2024-10-01", end="2025-01-08", seed=0):
    """A stand-in copy of the features table, built as Step 4 builds it: three forecasts for each place, and the two averages. The price leans hard on the wind off IJmuiden and not at all on Groningen."""
    rng = np.random.default_rng(seed)
    points = make_points()
    hours = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h", name="delivery_time")
    n = len(hours)
    table = pd.DataFrame({"load_fc_nl": 12000 + 2500 * np.sin((hours.hour - 8) / 24 * 2 * np.pi) + rng.normal(0, 300, n)}, index=hours)
    for place in points["name"]:
        table[f"{place}_wind_speed_100m"] = rng.gamma(2.0, 4.0, n)
        table[f"{place}_shortwave_radiation"] = np.clip(np.sin((hours.hour - 6) / 12 * np.pi), 0, None) * rng.uniform(200, 700, n)
        table[f"{place}_temperature_2m"] = 8 + 6 * np.sin((hours.hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 1, n)
    table.insert(0, "price", 90 - 3 * table["sea_ijmuiden_wind_speed_100m"] - 0.02 * table["bavaria_shortwave_radiation"] + rng.normal(0, 2, n))
    table["price_lag_24"] = table["price"].shift(24)
    table["price_lag_168"] = table["price"].shift(168)
    table["hour"] = hours.hour
    wind = [f"{name}_wind_speed_100m" for name in points.loc[points["role"] == "wind", "name"]]
    sun = [f"{name}_shortwave_radiation" for name in points.loc[points["role"] == "sun", "name"]]
    table["wind_index"] = table[wind].mean(axis=1)
    table["sun_index"] = table[sun].mean(axis=1)
    return table.dropna()                                               # as in Step 4: the first week has no seven-day lag


def make_forecasts():
    """Two days of forecasts with round errors. The real price is 100. The full model says 90, the model without place a says 89, and the model without place b says 90.5."""
    hours = pd.date_range("2025-01-01", periods=48, freq="h", name="delivery_time")
    return pd.DataFrame({"price": 100.0, ko.NOTHING: 90.0, "a": 89.0, "b": 90.5}, index=hours)


def larger_error_first(real, first, second):
    """A stand-in for the test of chance: 0.01 when the first forecast misses by more than the second, and 0.8 when it does not."""
    return 0.01 if np.abs(real - first).mean() > np.abs(real - second).mean() else 0.8


def test_with_a_place_taken_away_none_of_its_columns_is_left_among_the_clues():
    table, points = make_features(), make_points()
    left = ko.without(table, points, "groningen")
    assert not [name for name in left.columns if name.startswith("groningen_")]
    assert ko.own_columns("groningen") == [f"groningen_{variable}" for variable in om.VARIABLES] and len(om.VARIABLES) == 3
    assert list(left.columns) == [name for name in table.columns if not name.startswith("groningen_")]     # the others keep their order
    assert left.shape == (len(table), table.shape[1] - 3) and left["price"].equals(table["price"])


def test_the_average_a_place_fed_is_worked_out_again_from_the_others():
    table, points = make_features(), make_points()
    before = table.copy()
    left = ko.without(table, points, "groningen")                       # one of the four wind places
    others = ["sea_ijmuiden_wind_speed_100m", "sea_zeeland_wind_speed_100m", "de_coast_wind_speed_100m"]
    assert np.allclose(left["wind_index"], table[others].mean(axis=1)) and not np.allclose(left["wind_index"], table["wind_index"])
    assert left["sun_index"].equals(table["sun_index"])                 # the sun average never used Groningen
    left = ko.without(table, points, "bavaria")                         # one of the two sun places
    assert left["sun_index"].equals(table["de_bilt_shortwave_radiation"]) and left["wind_index"].equals(table["wind_index"])
    assert table.equals(before)                                         # the table handed in is not changed


def test_taking_nothing_away_leaves_the_clues_exactly_as_they_are():
    table = make_features()
    assert ko.without(table, make_points(), ko.NOTHING) is table


def test_a_name_that_is_no_place_is_refused():
    with pytest.raises(AssertionError, match="rotterdam is not one of the places"):
        ko.without(make_features(), make_points(), "rotterdam")
    alone = make_points().iloc[:5]                                      # without Bavaria, De Bilt is the only sun place
    with pytest.raises(AssertionError, match="the only sun place"):
        ko.without(make_features(), alone, "de_bilt")


def test_the_replay_with_nothing_taken_away_gives_the_saved_error(tmp_path):
    table, points = make_features(), make_points()
    step_6 = rp.replay(table, DAYS, gbm.make_gbm(FAST))                 # what Step 6 does, with the small model
    again = ko.replay_without(table, points, ko.NOTHING, DAYS, FAST, folder=tmp_path)
    assert again.equals(step_6)
    saved = rp.mae(table.loc[step_6.index, "price"], step_6)
    assert ko.same_error(rp.mae(table.loc[again.index, "price"], again), saved) == ""
    assert "cannot be trusted" in ko.same_error(saved + 0.01, saved) and f"{saved + 0.01:.6f}" in ko.same_error(saved + 0.01, saved)


def test_a_replay_that_is_already_saved_is_not_run_again(tmp_path, monkeypatch):
    made = []

    def make(settings, columns=None, window=gbm.WINDOW):
        def forecast(known, day):
            made.append(day)
            return np.full(24, 50.0)
        return forecast

    monkeypatch.setattr(gbm, "make_gbm", make)                          # a stand-in model that counts the days it is asked for
    table, points = make_features(), make_points()
    first = ko.replay_without(table, points, "groningen", DAYS, FAST, folder=tmp_path)
    assert len(made) == len(DAYS)
    second = ko.replay_without(table, points, "groningen", DAYS, FAST, folder=tmp_path)
    assert len(made) == len(DAYS) and second.equals(first)              # read from the file, not worked out again
    ko.replay_without(table, points, "bavaria", DAYS, FAST, folder=tmp_path)
    assert len(made) == 2 * len(DAYS)                                   # another place is another replay, with a file of its own
    assert sorted(file.name for file in tmp_path.iterdir()) == ["gbm_364_trees20_leaves7_l1_without_bavaria.csv",
                                                                "gbm_364_trees20_leaves7_l1_without_groningen.csv"]


def test_a_rise_is_measured_against_the_full_model_not_against_same_as_last_week():
    table = ko.score(make_forecasts(), test=larger_error_first)
    assert list(table.columns) == ["mae_without", "rise_percent", "p_value", "more_than_chance", "rank"] and table.index.name == "place"
    assert table.loc["a", "mae_without"] == 11 and np.isclose(table.loc["a", "rise_percent"], 10)       # 11 over the full model's 10
    assert table.loc["b", "mae_without"] == 9.5 and np.isclose(table.loc["b", "rise_percent"], -5)      # a place can come out below zero
    assert ko.NOTHING not in table.index and list(table.index) == ["a", "b"] and list(table["rank"]) == [1, 2]


def test_the_test_of_chance_asks_whether_the_full_model_beats_the_model_without_the_place():
    handed = []

    def test(real, first, second):
        handed.append((first[0, 0], second[0, 0]))
        return larger_error_first(real, first, second)

    table = ko.score(make_forecasts(), test=test)
    assert handed[0] == (89.0, 90.0) and handed[2] == (90.5, 90.0)      # the model without the place first, the full model second
    assert table.loc["a", "p_value"] == 0.01 and bool(table.loc["a", "more_than_chance"])
    assert table.loc["b", "p_value"] == 0.8 and not table.loc["b", "more_than_chance"]
    assert ko.ALPHA == gbm.ALPHA == 0.05


def test_scores_that_are_not_whole_or_not_ranked_are_named():
    table = ko.score(make_forecasts(), test=larger_error_first)
    points = pd.DataFrame({"name": ["a", "b"], "role": ["wind", "wind"]})
    assert ko.faults(table, points) == []
    assert "do not hold each place" in ko.faults(table.iloc[:1], points)[0]
    blank = table.copy()
    blank.loc["a", "p_value"] = np.nan
    assert ko.faults(blank, points) == ["a score is blank"]
    assert ko.faults(table.iloc[::-1], points) == ["the places are not ranked from the largest rise to the smallest"]


def test_the_saved_scores_read_back_and_a_missing_file_says_what_to_run(tmp_path):
    table = ko.score(make_forecasts(), test=larger_error_first)
    table.to_csv(tmp_path / "scores.csv")
    back = ko.read_scores(tmp_path / "scores.csv")
    assert back.index.name == "place" and list(back.columns) == list(table.columns) and np.allclose(back["rise_percent"], [10, -5])
    assert list(back["more_than_chance"]) == [True, False] and list(back["rank"]) == [1, 2]
    with pytest.raises(AssertionError, match="Run python -m src.models.knockout first"):
        ko.read_scores(tmp_path / "missing.csv")


def test_a_place_the_price_leans_on_matters_more_than_one_it_ignores(tmp_path):
    table, points = make_features(), make_points()
    forecasts = pd.DataFrame({"price": table.loc[table.index >= DAYS[0], "price"]})
    for place in (ko.NOTHING, "sea_ijmuiden", "groningen"):
        forecasts[place] = ko.replay_without(table, points, place, DAYS, FAST, folder=tmp_path)
    scores = ko.score(forecasts, test=larger_error_first)
    assert scores.loc["sea_ijmuiden", "rise_percent"] > 20 and scores.loc["sea_ijmuiden", "rank"] == 1
    assert abs(scores.loc["groningen", "rise_percent"]) < scores.loc["sea_ijmuiden", "rise_percent"] / 4