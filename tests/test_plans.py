import numpy as np
import pandas as pd
import pytest

import src.dispatch.battery as bat
import src.dispatch.plans as pl


def make_forecasts(days=5, seed=0):
    """A stand-in copy of the forecasts table: prices with a midday dip and an evening peak, and three forecasts of them."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2025-06-01", periods=24 * days, freq="h", name="delivery_time")
    shape = 60 - 50 * np.exp(-((hours.hour - 13) ** 2) / 8) + 60 * np.exp(-((hours.hour - 19) ** 2) / 6)
    table = pd.DataFrame({"price": shape + rng.normal(0, 8, len(hours))}, index=hours)
    table["naive"] = table["price"] + rng.normal(0, 30, len(hours))     # a poor forecast
    table["lear"] = table["price"] + rng.normal(0, 12, len(hours))      # a better one
    table["gbm"] = table["price"] + rng.normal(0, 6, len(hours))        # the best of the three
    return table


def make_saved(days=5):
    """What saves, made by functions from the stand-in forecasts: the hourly plans and the daily profits."""
    return bat.play_all(make_forecasts(days))


def make_plan():
    """One day planned by hand for two made-up players, small enough to check with a pencil. The price is 20 until 06:00, 50 until 18:00 and 100 after that. `early` buys for three hours and sells for two. `late` does nothing."""
    hours = pd.date_range("2025-06-01", periods=24, freq="h", name="delivery_time")
    plan = pd.DataFrame({"price": np.where(hours.hour < 6, 20.0, np.where(hours.hour < 18, 50.0, 100.0)),
                         "early": 0.0, "late": 0.0}, index=hours)
    plan.iloc[[0, 1, 2], 1] = [-1.0, -1.0, -0.125]                      # buys 2.125 MWh at 20
    plan.iloc[[18, 19], 1] = [1.0, 0.875]                               # sells 1.875 MWh at 100
    return plan


def test_the_profit_worked_out_from_a_plan_equals_the_profit_step_7_saved():
    plans, profits = make_saved()
    again = pl.replayed(pl.hours_table(plans))
    assert again.shape == (5, 4) and list(again.columns) == list(profits.columns) == ["perfect", "gbm", "lear", "naive"]
    assert np.allclose(again.to_numpy(), profits.to_numpy(), rtol=0, atol=1e-9)
    day = plans.loc["2025-06-02"]                                       # and one day, paid out by Step 7's own till
    assert again.loc["2025-06-02", "gbm"] == pytest.approx(bat.settle(day["price"], *pl.sides(day["gbm"])))
    assert pl.faults(plans, profits) == []


def test_every_day_has_a_row_for_every_hour_and_every_player():
    plans, _ = make_saved(days=3)
    table = pl.hours_table(plans)
    assert len(table) == 3 * 24 * 4 and not table.duplicated(["time", "player"]).any()
    assert (table.groupby(["day", "player"]).size() == 24).all()
    assert list(table.columns) == ["time", "day", "hour", "player", "price", "output_mw", "action", "cash"]
    assert list(table["player"].head(4)) == ["perfect", "gbm", "lear", "naive"]
    first = table.iloc[0]
    assert (first["time"], first["day"], first["hour"]) == (pd.Timestamp("2025-06-01"), pd.Timestamp("2025-06-01"), 0)
    assert (table.groupby("time")["price"].nunique() == 1).all()        # an hour has one real price, on all four of its rows
    assert table.loc[table["player"] == "lear", "output_mw"].tolist() == plans["lear"].tolist()


def test_an_hour_is_buying_selling_or_idle_and_never_two_of_them():
    table = pl.hours_table(make_saved()[0])
    assert set(table["action"]) == {"buy", "sell", "idle"}
    assert (table.loc[table["action"] == "buy", "output_mw"] < 0).all() and (table.loc[table["action"] == "sell", "output_mw"] > 0).all()
    assert (table.loc[table["action"] == "idle", "output_mw"].abs() <= pl.SLACK).all()
    charge, discharge = pl.sides(table["output_mw"])
    assert np.minimum(charge, discharge).max() == 0 and np.array_equal(discharge - charge, table["output_mw"])
    assert list(pl.actions([-1.0, -0.128, 0.0, 1e-9, 0.94])) == ["buy", "buy", "idle", "idle", "sell"]   # a rounding crumb is no trade


def test_an_idle_hour_earns_nothing_and_being_paid_to_take_power_is_money_in():
    assert list(pl.cash([-50.0, -50.0, 40.0], [0.0, -1.0, 0.5])) == [0.0, 50.0, 20.0]
    assert str(pl.cash([-50.0], [0.0])[0]) == "0.0"                     # and not -0.0, which would end up in the CSV file
    prices, charge, discharge = np.array([10.0, 100.0, 50.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.5, 0.0])
    assert list(pl.cash(prices, discharge - charge, wear=5.0)) == [-15.0, 47.5, 0.0]
    assert pl.cash(prices, discharge - charge, wear=5.0).sum() == bat.settle(prices, charge, discharge, wear=5.0) == 32.5


def test_the_count_of_hours_can_be_checked_by_hand():
    table = pl.hours_table(make_plan(), players=("early", "late"))
    early = table[table["player"] == "early"].set_index("hour")
    assert early.loc[[0, 1, 2, 18, 19], "cash"].tolist() == [-20.0, -20.0, -2.5, 100.0, 87.5]
    assert early.loc[[0, 2, 3, 18], "action"].tolist() == ["buy", "buy", "idle", "sell"]
    counts = pl.count_hours(table, players=("early", "late"))
    assert counts.loc["early"].to_dict() == {"buy_hours": 3, "sell_hours": 2, "idle_hours": 19, "part_hours": 2,
                                             "mwh_bought": 2.125, "mwh_sold": 1.875, "profit": 145.0}
    assert counts.loc["late"].to_dict() == {"buy_hours": 0, "sell_hours": 0, "idle_hours": 24, "part_hours": 0,
                                            "mwh_bought": 0.0, "mwh_sold": 0.0, "profit": 0.0}


def test_a_plan_the_battery_could_not_carry_out_is_named():
    plans, profits = make_saved()
    greedy = plans.copy()
    greedy.loc["2025-06-02 19:00", "lear"] = 2.0                        # twice the battery's power, in one hour
    wrong = pl.faults(greedy, profits)
    assert wrong[0].startswith("the plan of lear for 2025-06-02 moves more than its power")
    assert any(phrase.startswith("lear earned EUR") for phrase in wrong)    # and it no longer earns what was saved
    assert not any("gbm" in phrase or "naive" in phrase or "perfect" in phrase for phrase in wrong)


def test_a_table_step_7_did_not_save_whole_is_named():
    plans, profits = make_saved()
    assert pl.faults(plans.iloc[:-1], profits) == ["2025-06-05 has 23 hours in battery_plans, where a day has 24"]
    assert pl.faults(plans, profits.iloc[:-1]) == [
        "battery_plans has 5 days and battery_profits has 4, or the days differ. Rerun Step 7's command"]
    blank = plans.copy()
    blank.iloc[5, 2] = float("nan")
    assert pl.faults(blank, profits) == ["battery_plans has a blank value. Rerun Step 7's command"]
    assert pl.faults(plans.drop(columns="lear"), profits) == [
        "battery_plans or battery_profits has no column called: lear. Rerun Step 7's command"]


def test_a_plan_that_disagrees_with_the_saved_profit_stops_the_command_before_anything_is_saved(tmp_path):
    plans, profits = make_saved()
    path = tmp_path / "reports" / "plans_hours.csv"
    other = profits.copy()
    other.loc["2025-06-03", "gbm"] += 1.0                               # as if battery_profits came from another run than battery_plans
    with pytest.raises(AssertionError) as stopped:
        pl.report(plans, other, path)
    assert "gbm earned EUR" in str(stopped.value) and "on 2025-06-03 by its plan in battery_plans" in str(stopped.value)
    assert "(days that differ: 1)" in str(stopped.value) and "lear" not in str(stopped.value)
    assert not path.parent.exists()

    counts = pl.report(plans, profits, path)                            # the same plans with their own profits go through
    saved = pd.read_csv(path, index_col="player")
    assert saved.index.tolist() == ["perfect", "gbm", "lear", "naive"] and saved["profit"].tolist() == pytest.approx(profits.sum().tolist())
    assert (counts[["buy_hours", "sell_hours", "idle_hours"]].sum(axis=1) == 5 * 24).all()