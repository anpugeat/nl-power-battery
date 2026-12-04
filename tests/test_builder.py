import numpy as np
import pandas as pd
import pytest

import src.dispatch.battery as bat
import src.doe.builder as bld
import src.doe.whatif as wi

SMALL = {"duration": (1.0, 4.0), "efficiency": (0.85,), "wear": (0.0, 10.0, 20.0), "cycles": (1.0,)}    # six batteries, so 24 runs
ENDS = {"duration": (1.0, 4.0), "efficiency": (0.85,), "wear": (0.0, 20.0), "cycles": (1.0,), "forecast": ("naive", "gbm")}   # Step 8's plan for them: 8 runs
EARNS = {"perfect": 1.0, "gbm": 0.8, "lear": 0.7, "naive": 0.5}         # the share of the perfect profit each player makes in make_daily


def make_forecasts(start="2025-12-29", days=6, seed=0):
    """A stand-in copy of the forecasts table that runs across a new year: prices with a dip and a peak, and three forecasts."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range(start, periods=24 * days, freq="h", name="delivery_time")
    shape = 60 - 50 * np.exp(-((hours.hour - 13) ** 2) / 8) + 60 * np.exp(-((hours.hour - 19) ** 2) / 6)
    table = pd.DataFrame({"price": shape + rng.normal(0, 8, len(hours))}, index=hours)
    table["naive"] = table["price"] + rng.normal(0, 30, len(hours))     # a poor forecast
    table["lear"] = table["price"] + rng.normal(0, 12, len(hours))      # a fair one
    table["gbm"] = table["price"] + rng.normal(0, 6, len(hours))        # a better one
    return table


def make_daily(days=6):
    """Made-up daily profits for all 160 runs, across a new year. Perfect foresight earns 100 EUR a day for each hour of storage, less 2 EUR for each euro of wear, and the others earn their share of that."""
    runs = bld.run_list()
    index = pd.date_range("2025-12-29", periods=days, freq="D", name="delivery_date")
    a_day = (100.0 * runs["duration"] - 2.0 * runs["wear"]) * runs["player"].map(EARNS)
    return pd.DataFrame({name: amount for name, amount in a_day.items()}, index=index)


def make_step8(daily):
    """Step 8's results as reports/whatif_runs.csv holds them, for the runs it shares with the builder."""
    plan = wi.design()
    return wi.run_table(plan, daily[list(plan.index)])[["days", "profit"]]


def test_the_grid_has_160_runs_each_one_once():
    runs = bld.run_list()
    assert len(runs) == 160 and runs.index.is_unique and runs.index.name == "run"
    assert list(runs.columns) == ["duration", "efficiency", "wear", "cycles", "player"]
    assert not runs.duplicated().any() and len(runs.drop(columns="player").drop_duplicates()) == 40     # 40 batteries
    assert (runs.groupby(["duration", "efficiency", "wear", "cycles"])["player"].agg(list).map(tuple) == bld.PLAYERS).all()
    assert sorted(runs["wear"].unique()) == [0, 5, 10, 15, 20] and sorted(runs["duration"].unique()) == [1, 4]
    assert sorted(runs["efficiency"].unique()) == [0.80, 0.92] and sorted(runs["cycles"].unique()) == [1, 2]
    assert runs.index[0] == "perfect_hours1_eff80_wear0_cycles1" and runs.index[-1] == "naive_hours4_eff92_wear20_cycles2"
    assert len(bld.run_list(SMALL)) == 24


def test_step_8_already_made_32_of_the_runs_under_the_same_names():
    runs, plan = bld.run_list(), wi.design()
    assert set(plan.index) <= set(runs.index) and len(plan) == 32
    for name in plan.index:                                             # the same name means the same battery and the same forecast
        assert bld.setting_of(runs.loc[name]) == plan.loc[name].to_dict()
    assert set(runs.loc[plan.index, "wear"]) == {0, 20} and set(runs.loc[plan.index, "player"]) == {"naive", "gbm"}


def test_each_player_plans_from_its_own_column_and_perfect_foresight_from_the_real_price():
    runs = bld.run_list()
    seen = {player: bld.setting_of(runs[runs["player"] == player].iloc[0])["forecast"] for player in bld.PLAYERS}
    assert seen == {"perfect": "price", "gbm": "gbm", "lear": "lear", "naive": "naive"}
    setting = bld.setting_of(runs.loc["lear_hours4_eff92_wear15_cycles2"])
    assert setting == {"duration": 4.0, "efficiency": 0.92, "wear": 15.0, "cycles": 2.0, "forecast": "lear"}
    assert wi.battery_for(setting) == pytest.approx({"power": 1.0, "capacity": 4.0, "eta_c": 0.92 ** 0.5, "eta_d": 0.92 ** 0.5,
                                                     "wear": 15.0, "max_cycles": 2.0})


def test_a_run_that_is_already_saved_is_not_run_again(tmp_path, monkeypatch):
    table, runs = make_forecasts(), bld.run_list(SMALL)
    step8 = wi.play_design(table, wi.design(ENDS), tmp_path)            # Step 8 comes first, and leaves 8 files
    played, real_play = [], bat.play
    monkeypatch.setattr(bat, "play", lambda *given: played.append(given[1]) or real_play(*given))

    daily = bld.play_runs(table, runs, tmp_path)
    assert list(daily.columns) == list(runs.index) and len(daily) == 6 and daily.notna().all().all()
    assert len(played) == 24 - 8 and sorted(set(played)) == ["gbm", "lear", "naive", "price"]
    assert played.count("price") == 6 and played.count("lear") == 6 and played.count("gbm") == 2    # only the wear in between
    assert daily[list(step8.columns)].equals(step8)                     # the shared runs are Step 8's own, read from its files
    assert len(list(tmp_path.glob("*.csv"))) == 24

    again = bld.play_runs(table, runs, tmp_path)
    assert len(played) == 16 and again.equals(daily)                    # a second start plays nothing


def test_a_command_that_was_stopped_goes_on_where_it_was(tmp_path, monkeypatch):
    table, runs = make_forecasts(), bld.run_list(SMALL)
    bld.play_runs(table, runs.iloc[:10], tmp_path)                      # as if the command was stopped after ten runs
    played, real_play = [], bat.play
    monkeypatch.setattr(bat, "play", lambda *given: played.append(given[1]) or real_play(*given))
    bld.play_runs(table, runs, tmp_path)
    assert len(played) == 14


def test_perfect_foresight_is_never_beaten(tmp_path):
    table, runs = make_forecasts(), bld.run_list(SMALL)
    daily = bld.play_runs(table, runs, tmp_path)
    step8 = wi.run_table(wi.design(ENDS), wi.play_design(table, wi.design(ENDS), tmp_path))
    assert bld.faults(daily, step8, SMALL, levels=ENDS) == []
    for _, battery in runs.groupby(list(SMALL)):
        top = battery.index[battery["player"] == "perfect"][0]
        assert (daily[battery.index].le(daily[top] + bld.SLACK, axis=0)).all().all()
    assert daily["perfect_hours4_eff85_wear0_cycles1"].sum() > daily["gbm_hours4_eff85_wear0_cycles1"].sum() > 0

    lucky = daily.copy()
    lucky.loc["2025-12-31", "naive_hours4_eff85_wear10_cycles1"] = lucky.loc["2025-12-31", "perfect_hours4_eff85_wear10_cycles1"] + 5.0
    assert bld.faults(lucky, step8, SMALL, levels=ENDS) == [
        "naive_hours4_eff85_wear10_cycles1 earned EUR 5.000000 more than perfect_hours4_eff85_wear10_cycles1 on 2025-12-31"]


def test_wear_never_adds_to_what_perfect_foresight_earns(tmp_path):
    daily = bld.play_runs(make_forecasts(), bld.run_list(SMALL), tmp_path)
    for hours in (1, 4):
        free, some, much = (daily[f"perfect_hours{hours}_eff85_wear{wear}_cycles1"] for wear in (0, 10, 20))
        assert (some <= free + bld.SLACK).all() and (much <= some + bld.SLACK).all() and much.sum() < free.sum()


def test_made_up_runs_that_hold_together_pass_every_check():
    daily = make_daily()
    assert bld.faults(daily, make_step8(daily)) == []


def test_a_run_that_is_missing_or_there_twice_is_named():
    daily = make_daily()
    step8 = make_step8(daily)
    phrase = "the grid has 160 runs and 159 of them were played, or a run is there twice"
    assert bld.faults(daily.drop(columns="lear_hours1_eff80_wear5_cycles1"), step8) == [phrase]
    twice = daily.rename(columns={"lear_hours1_eff80_wear5_cycles1": "lear_hours1_eff80_wear10_cycles1"})
    assert bld.faults(twice, step8) == [phrase]
    blank = daily.copy()
    blank.iloc[2, 7] = float("nan")
    assert bld.faults(blank, step8) == ["a daily profit is blank"]


def test_a_run_that_disagrees_with_step_8s_stops_the_command(tmp_path):
    daily = make_daily()
    step8 = make_step8(daily)
    other = step8.copy()
    other.loc[("gbm_hours4_eff92_wear20_cycles2", 2026), "profit"] += 1.0      # as if Step 8's file came from other forecasts
    with pytest.raises(AssertionError) as stopped:
        bld.report(daily, other, tmp_path / "reports" / "builder_scores.csv")
    assert ("gbm_hours4_eff92_wear20_cycles2 made EUR 864.00 in 3 days of 2026 here, and EUR 865.00 in 3 days in "
            "reports/whatif_runs.csv (runs and years that differ: 1). Rerun Step 8's command") in str(stopped.value)      # 288 EUR a day
    assert not (tmp_path / "reports").exists()                          # nothing is written when a check fails

    fewer = step8.copy()
    fewer["days"] = fewer["days"] + 1                                   # Step 8 played more days than the builder has
    assert "runs and years that differ: 64" in bld.faults(daily, fewer)[0]
    gone = step8.drop(index="naive_hours1_eff80_wear0_cycles1", level="run")
    assert bld.faults(daily, gone) == ["reports/whatif_runs.csv lacks 1 of the 32 runs the two steps share, such as "
                                       "naive_hours1_eff80_wear0_cycles1. Rerun Step 8's command, python -m src.doe.whatif"]


def test_step_8s_years_are_checked_one_by_one_and_a_year_it_left_out_is_no_fault():
    daily = make_daily()
    step8 = make_step8(daily)
    assert bld.faults(daily, step8.xs(2025, level="year", drop_level=False)) == []


def test_the_scores_can_be_checked_by_hand():
    scores = bld.score_table(make_daily())
    assert len(scores) == 160 and scores.index.name == "run"
    assert list(scores.columns) == ["duration", "efficiency", "wear", "cycles", "player", "days", "profit", "profit_a_year",
                                    "share_of_perfect"]
    best = scores.loc["perfect_hours4_eff92_wear5_cycles1"]             # 400 less 10 is 390 EUR a day, for six days
    assert (best["days"], best["profit"], best["profit_a_year"], best["share_of_perfect"]) == (6, 2340.0, 142350.0, 1.0)
    mine = scores.loc["gbm_hours4_eff92_wear5_cycles1"]
    assert mine["profit"] == pytest.approx(1872.0) and mine["profit_a_year"] == pytest.approx(113880.0)
    assert mine["share_of_perfect"] == pytest.approx(0.8)
    assert scores.groupby("player")["share_of_perfect"].mean().to_dict() == pytest.approx(EARNS)


def test_a_share_is_measured_against_perfect_foresight_with_the_same_battery():
    daily = make_daily()
    daily["gbm_hours1_eff80_wear20_cycles1"] = 30.0                     # perfect foresight earns 60 EUR a day with this battery
    scores = bld.score_table(daily)
    assert scores.loc["gbm_hours1_eff80_wear20_cycles1", "share_of_perfect"] == pytest.approx(0.5)
    assert scores.loc["gbm_hours4_eff80_wear20_cycles1", "share_of_perfect"] == pytest.approx(0.8)


def test_the_scores_are_saved_and_read_back_as_they_were(tmp_path):
    daily = make_daily()
    path = tmp_path / "new" / "builder_scores.csv"                      # a fresh copy of the repository may lack the folder
    scores = bld.report(daily, make_step8(daily), path)
    saved = bld.read_scores(path)
    assert len(saved) == 160 and list(saved.columns) == list(scores.columns) and list(saved.index) == list(scores.index)
    assert saved["profit_a_year"].to_numpy() == pytest.approx(scores["profit_a_year"].to_numpy())
    assert path.read_text().splitlines()[0] == "run,duration,efficiency,wear,cycles,player,days,profit,profit_a_year,share_of_perfect"
    with pytest.raises(AssertionError, match="Run python -m src.doe.builder first"):
        bld.read_scores(tmp_path / "nowhere.csv")


def test_a_battery_that_earns_nothing_even_with_perfect_foresight_stops_the_command(tmp_path):
    daily = make_daily()
    names = [f"{player}_hours1_eff80_wear20_cycles1" for player in bld.PLAYERS]
    daily[names] = 0.0
    with pytest.raises(AssertionError, match="there is no share to work out"):
        bld.report(daily, make_step8(daily), tmp_path / "builder_scores.csv")
    assert not (tmp_path / "builder_scores.csv").exists()