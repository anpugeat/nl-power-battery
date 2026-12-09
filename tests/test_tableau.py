import pandas as pd
import pytest

import src.doe.builder as bld
import src.ingest.market as mk
import src.report.tableau as tab

SPRING, AUTUMN = "2025-03-30", "2025-10-26"      # the two days of 2025 on which the Amsterdam clock changes


def make_forecasts(start="2025-03-01", days=40, missing=()):
    """Hourly prices with three forecasts whose errors are known exactly: my model is 2 EUR too high in every hour, the textbook method 4 too low and same-as-last-week 10 too high."""
    hours = pd.date_range(start, periods=days * 24, freq="h", name="delivery_time")
    hours = hours[~hours.normalize().isin(pd.to_datetime(list(missing)))]
    price = pd.Series(40.0 + hours.hour + hours.day, index=hours)
    return pd.DataFrame({"price": price, "naive": price + 10, "lear": price - 4, "gbm": price + 2})


def test_every_hour_has_a_row_for_each_player_and_a_clock_change_day_has_24_hours_like_any_other():
    forecasts = pd.concat([make_forecasts(SPRING, days=2), make_forecasts(AUTUMN, days=2)])
    table = tab.hourly_table(forecasts)
    assert len(table) == 4 * 24 * 4 and not table.duplicated(["time", "player"]).any()
    assert (table.groupby(["day", "player"]).size() == 24).all()
    assert list(table["player"].head(4)) == ["perfect", "gbm", "lear", "naive"]
    first = table.iloc[0]
    assert (first["time"], first["day"], first["month"], first["hour"]) == (
        pd.Timestamp(SPRING), pd.Timestamp(SPRING), pd.Timestamp("2025-03-01"), 0)
    assert sorted(table.loc[table["day"] == pd.Timestamp(AUTUMN), "hour"].unique()) == list(range(24))


def test_perfect_foresight_is_the_real_price_and_has_no_error():
    table = tab.hourly_table(make_forecasts(days=3))
    real = table[table["player"] == "perfect"]
    assert (real["player_name"] == "Real price").all() and (real["forecast"] == real["price"]).all()
    assert real[["error", "abs_error", "abs_error_naive"]].isna().all().all()
    assert table.loc[table["player"] != "perfect", ["error", "abs_error", "abs_error_naive"]].notna().all().all()


def test_an_error_is_the_forecast_minus_the_price_and_every_row_carries_all_three_forecasts():
    table = tab.hourly_table(make_forecasts(days=3))
    errors = table.groupby("player")[["error", "abs_error", "abs_error_naive"]].mean()
    assert errors.loc["gbm"].tolist() == [2, 2, 10] and errors.loc["lear"].tolist() == [-4, 4, 10]
    assert errors.loc["naive"].tolist() == [10, 10, 10]
    names = table.drop_duplicates("player").set_index("player")["player_name"]
    assert names[["gbm", "lear", "naive"]].tolist() == ["My model", "Textbook method", "Same as last week"]
    for name in ("gbm", "lear", "naive"):                      # the hover box reads these from whichever row is under the pointer
        assert (table.groupby("time")[f"forecast_{name}"].nunique() == 1).all()
        assert (table.loc[table["player"] == name, f"forecast_{name}"] == table.loc[table["player"] == name, "forecast"]).all()

def make_profits(forecasts=None):
    """Daily profits in round numbers, for the days of the forecasts: perfect foresight earns 100 EUR every day, my model 80, the textbook method 70 and same-as-last-week 50."""
    days = (make_forecasts() if forecasts is None else forecasts).index.normalize().unique().rename("delivery_date")
    return pd.DataFrame({"perfect": 100.0, "gbm": 80.0, "lear": 70.0, "naive": 50.0}, index=days)


def make_plans(forecasts=None, profits=None):
    """Hourly plans as Step 7 saves them, which earn exactly the profits of make_profits: each player buys 1 MW at 03:00, and sells at 18:00 as much as brings the day to its profit. No real battery could do that, and the export does not ask."""
    forecasts = make_forecasts() if forecasts is None else forecasts
    profits = make_profits(forecasts) if profits is None else profits
    hours, price = forecasts.index, forecasts["price"]
    cost = price[hours.hour == 3].to_numpy()                   # what each day's one purchase costs
    plans = pd.DataFrame({"price": price})
    for name in profits.columns:
        plans[name] = 0.0
        plans.loc[hours.hour == 3, name] = -1.0
        plans.loc[hours.hour == 18, name] = (profits[name].to_numpy() + cost) / price[hours.hour == 18].to_numpy()
    return plans


def test_the_trend_columns_can_be_checked_by_hand():
    forecasts = make_forecasts()
    trend = tab.trends(make_profits(forecasts), forecasts)
    last = {name: table.iloc[-1] for name, table in trend.items()}
    assert last["capture_30d"].tolist() == [1.0, 0.8, 0.7, 0.5]
    assert last["per_year_30d"].tolist() == [36500.0, 29200.0, 25550.0, 18250.0]
    assert pd.isna(last["rmae_30d"]["perfect"])
    assert last["rmae_30d"][["gbm", "lear", "naive"]].tolist() == pytest.approx([0.2, 0.4, 1.0])
    for table in trend.values():                               # 40 days: the first 29 have no full window behind them
        assert table.iloc[:29].isna().all().all() and table.iloc[29:][["gbm", "lear", "naive"]].notna().all().all()


def test_the_30_day_share_looks_back_and_never_forward():
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    lucky = profits.copy()
    lucky.loc["2025-04-05", "gbm"] = 100.0                     # day 36 of 40: my model has one perfect day
    before, after = tab.trends(profits, forecasts)["capture_30d"]["gbm"], tab.trends(lucky, forecasts)["capture_30d"]["gbm"]
    assert after.loc[:"2025-04-04"].equals(before.loc[:"2025-04-04"])
    assert after.loc["2025-04-05":].tolist() == pytest.approx([(29 * 80 + 100) / 3000] * 5)


def test_a_window_is_30_days_of_the_calendar_even_when_a_day_is_missing():
    forecasts = make_forecasts(missing=["2025-03-20"])
    trend = tab.trends(make_profits(forecasts), forecasts)
    assert trend["capture_30d"]["gbm"].first_valid_index() == pd.Timestamp("2025-03-30")
    assert trend["capture_30d"].loc["2025-03-30", "gbm"] == 0.8    # 29 days played out of 30, and the share is unchanged
    assert trend["per_year_30d"].loc["2025-03-30", "gbm"] == 29200.0   # the average day, times 365

def test_every_day_appears_once_for_each_player():
    forecasts = make_forecasts(missing=["2025-03-20"])
    table = tab.daily_table(make_profits(forecasts), forecasts)
    assert len(table) == 39 * 4 and not table.duplicated(["day", "player"]).any()
    assert table["day"].is_monotonic_increasing and table["player"].tolist() == ["perfect", "gbm", "lear", "naive"] * 39
    assert pd.Timestamp("2025-03-20") not in set(table["day"])
    assert list(table.columns) == ["day", "player", "player_name", "profit", "profit_perfect", "profit_gbm", "profit_lear",
                                   "profit_naive", "capture_30d", "per_year_30d", "rmae_30d"]
    assert table.drop_duplicates("player")["player_name"].tolist() == ["Perfect foresight", "My model", "Textbook method",
                                                                       "Same as last week"]


def test_the_repeated_columns_carry_the_same_four_profits_on_all_four_rows_of_a_day():
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    profits["gbm"] = 60.0 + pd.Series(range(40), index=profits.index)      # a different profit every day
    table = tab.daily_table(profits, forecasts)
    for name in ("perfect", "gbm", "lear", "naive"):
        assert (table.groupby("day")[f"profit_{name}"].nunique() == 1).all()
        assert (table.loc[table["player"] == name, f"profit_{name}"] == table.loc[table["player"] == name, "profit"]).all()
    mine = table[table["player"] == "gbm"]
    assert mine["profit"].sum() == profits["gbm"].sum()
    assert mine["profit"].sum() / mine["day"].nunique() * 365 == profits["gbm"].sum() / 40 * 365   # the README's profit a year
    assert mine["capture_30d"].iloc[-1] == pytest.approx(profits["gbm"].iloc[-30:].sum() / 3000)

def test_every_hour_of_a_plan_has_a_row_for_each_player_and_a_shade_for_its_cell():
    table = tab.plans_table(make_plans(make_forecasts(days=2)))
    assert len(table) == 2 * 24 * 4 and (table.groupby(["day", "player"]).size() == 24).all()
    assert list(table.columns) == ["time", "day", "hour", "player", "player_name", "price", "output_mw", "action", "shade", "cash",
                                   "action_text"]
    assert list(table["player"].head(4)) == ["perfect", "gbm", "lear", "naive"]
    assert list(table["player_name"].head(4)) == ["Perfect foresight", "My model", "Textbook method", "Same as last week"]
    assert set(table["shade"]) == {"idle", *[f"{name} {action}" for name in tab.PLAYERS for action in ("buy", "sell")]}
    mine = table[(table["player"] == "gbm") & (table["day"] == pd.Timestamp("2025-03-01"))].set_index("hour")
    assert mine.loc[0, ["price", "output_mw", "action", "shade", "cash", "action_text"]].tolist() == [41.0, 0.0, "idle", "idle", 0.0, "Idle"]
    assert mine.loc[3, ["price", "output_mw", "action", "shade", "cash", "action_text"]].tolist() == [
        44.0, -1.0, "buy", "gbm buy", -44.0, "Buys 1.00 MW"]
    assert mine.loc[18, ["action", "shade", "action_text"]].tolist() == ["sell", "gbm sell", "Sells 2.10 MW"]   # (80 + 44) / 59 MW
    assert (mine["action"] == "idle").sum() == 22 and mine["cash"].sum() == pytest.approx(80.0)     # the day's cells add up to its profit


def make_ladder():
    """Step 6's ladder as reports/ablation_scores.csv holds it, in round numbers."""
    return pd.DataFrame({"mae": [40.0, 30.0, 29.0, 28.0, 14.0], "rmae": [1.0, 0.75, 0.725, 0.7, 0.35]},
                        index=pd.Index(["naive", "lags", "+calendar", "+load", "+weather"], name="clues"))


def test_the_ladder_keeps_its_order_and_takes_the_dashboards_words():
    table = tab.ladder_table(make_ladder())
    assert table["rung"].tolist() == [1, 2, 3, 4, 5] and table["mae"].tolist() == [40.0, 30.0, 29.0, 28.0, 14.0]
    assert table["clue"].tolist() == ["Same as last week", "Past prices", "+ calendar", "+ load forecast", "+ weather forecast"]
    assert table["kind"].tolist() == ["baseline", "step", "step", "step", "model"]


def test_a_ladder_with_a_rung_out_of_place_is_refused():
    with pytest.raises(AssertionError, match="in order"):
        tab.ladder_table(make_ladder().iloc[[0, 2, 1, 3, 4]])

def make_live():
    """Four delivery days across the weekend the clocks go back: one forecast made at 09:45 Amsterdam time, one morning with no forecast, one made at 12:30, after the auction closed, and one made at 10:15 and not marked yet."""
    days = pd.DatetimeIndex(["2026-10-24", "2026-10-26", "2026-10-27"], name="delivery_date")
    made = pd.Series(["2026-10-23T07:45:00Z", "2026-10-25T11:30:00Z", "2026-10-26T09:15:00Z"], index=days)
    scores = pd.DataFrame({"made_at": made.iloc[:2], "on_time": [True, False], "mae_gbm": [10.0, 12.0], "mae_naive": [20.0, 18.0],
                           "hits_gbm": [0.75, 0.5], "hits_naive": [0.5, 0.5], "profit_perfect": [200.0, 180.0],
                           "profit_gbm": [150.0, 90.0], "profit_naive": [90.0, 100.0]}, index=days[:2])
    return made, scores


def test_bidding_ends_at_noon_the_day_before_in_summer_and_in_winter():
    close = tab.auction_close(pd.DatetimeIndex(["2026-07-02", "2026-01-15"]))
    assert close[0] == pd.Timestamp("2026-07-01 10:00", tz="UTC") and close[1] == pd.Timestamp("2026-01-14 11:00", tz="UTC")


def test_the_minutes_to_spare_are_counted_to_noon_in_amsterdam_on_the_day_before():
    table = tab.live_table(*make_live()).set_index("delivery_date")
    assert table["minutes_to_spare"].tolist()[0] == 135.0 and table["minutes_to_spare"].tolist()[2:] == [-30.0, 105.0]
    assert table.loc["2026-10-24", "made_at"] == pd.Timestamp("2026-10-23 09:45")      # summer time, two hours ahead of UTC
    assert table.loc["2026-10-27", "made_at"] == pd.Timestamp("2026-10-26 10:15")      # winter time, one hour ahead


def test_a_morning_with_no_forecast_is_a_row_too_and_a_late_forecast_is_not_on_time():
    table = tab.live_table(*make_live())
    assert table["delivery_date"].tolist() == list(pd.date_range("2026-10-24", "2026-10-27"))
    assert table["written"].tolist() == [True, False, True, True] and table["on_time"].tolist() == [True, False, False, True]
    skipped = table.iloc[1]
    assert pd.isna(skipped["made_at"]) and pd.isna(skipped["minutes_to_spare"])


def test_a_marked_day_carries_its_marks_and_an_unmarked_day_has_blanks():
    table = tab.live_table(*make_live()).set_index("delivery_date")
    assert table.loc["2026-10-24", list(tab.SCORED)].tolist() == [10.0, 20.0, 0.75, 0.5, 200.0, 150.0, 90.0]
    assert table.loc[["2026-10-25", "2026-10-27"], list(tab.SCORED)].isna().all().all()
    assert list(table.columns) == ["made_at", "minutes_to_spare", "written", "on_time", *tab.SCORED]


def test_the_record_is_read_as_step_9_wrote_it_and_is_empty_before_the_first_day(tmp_path):
    made, scores = tab.read_live(tmp_path / "live")
    assert made.empty and scores.empty
    table = tab.live_table(made, scores)
    assert len(table) == 0 and list(table.columns) == ["delivery_date", "made_at", "minutes_to_spare", "written", "on_time", *tab.SCORED]

    wanted_made, wanted_scores = make_live()
    (tmp_path / "live").mkdir()
    (tmp_path / "live/README.md").write_text("a note for visitors\n")
    for day, moment in wanted_made.items():                    # a page as Step 9's write_day saves it
        hours = pd.date_range(day, periods=24, freq="h", name="delivery_time")
        page = pd.DataFrame({"gbm": 50.0, "naive": 60.0, "gbm_plan": 0.0, "naive_plan": 0.0}, index=hours)
        page.assign(made_at=moment).to_csv(tmp_path / f"live/{day:%Y-%m-%d}.csv")
    wanted_scores.to_csv(tmp_path / "live/scores.csv")
    made, scores = tab.read_live(tmp_path / "live")
    assert made.tolist() == wanted_made.tolist() and made.index.equals(wanted_made.index)
    assert tab.live_table(made, scores).equals(tab.live_table(wanted_made, wanted_scores))

def make_built(profits=None, times=1.0):
    """Step 15's scores as reports/builder_scores.csv holds them, in round numbers, for as many days as the profits have. With perfect foresight a battery earns 50 EUR a day for each hour of storage, less 1 EUR for each euro of wear. The other players earn the shares of that which they earn in make_profits."""
    days = len(make_profits() if profits is None else profits)
    table = bld.run_list()
    share = table["player"].map({"perfect": 1.0, "gbm": 0.8, "lear": 0.7, "naive": 0.5})
    a_day = times * (50.0 * table["duration"] - table["wear"]) * share
    table["days"], table["profit"], table["profit_a_year"], table["share_of_perfect"] = days, a_day * days, a_day * 365, share
    return table


def test_the_builders_table_holds_whole_numbers_that_the_controls_can_match():
    table = tab.builder_table(make_built())
    assert len(table) == 160 and not table.duplicated(["storage_hours", "efficiency_percent", "fills", "wear", "player"]).any()
    assert list(table.columns) == ["storage_hours", "efficiency_percent", "fills", "wear", "player", "player_name", "profit_a_year",
                                   "share_of_perfect"]
    choices = {column: sorted(table[column].unique()) for column in table.columns[:4]}
    assert choices == {"storage_hours": [1, 4], "efficiency_percent": [80, 92], "fills": [1, 2], "wear": [0, 5, 10, 15, 20]}
    assert all(pd.api.types.is_integer_dtype(table[column]) for column in choices)      # 80, and never 80.0 or 0.8
    assert table["player"].tolist() == ["perfect", "gbm", "lear", "naive"] * 40
    assert table["player_name"].head(4).tolist() == ["Perfect foresight", "My model", "Textbook method", "Same as last week"]
    mine = table[(table["storage_hours"] == 4) & (table["efficiency_percent"] == 92) & (table["fills"] == 2) & (table["wear"] == 5)
                 & (table["player"] == "gbm")].iloc[0]
    assert mine["profit_a_year"] == pytest.approx(195 * 0.8 * 365) and mine["share_of_perfect"] == 0.8     # 200 less 5 EUR a day


def test_a_setting_that_is_not_a_whole_number_is_refused():
    odd = make_built()
    odd.loc[odd["efficiency"] == 0.92, "efficiency"] = 0.925   # 92.5% would need a control that holds half a point
    with pytest.raises(AssertionError, match="not a whole number"):
        tab.builder_table(odd)


def make_market(forecasts):
    """The market's three tables as Step 16 saves them, in agreement with the forecasts. Prices by day from 1 January 2024 to the last day of the forecasts: the forecasts' real price on their days and 30 EUR in every other hour. Older prices of 20 EUR for every hour of 2015. And a mix in round numbers to February 2025: 2,000 million kWh of gas a month and 500 of each other source."""
    price, columns = forecasts["price"], [f"h{hour:02d}" for hour in range(24)]
    days = pd.date_range("2024-01-01", price.index.max().normalize(), freq="D", name="delivery_date")
    daily = pd.DataFrame(30.0, index=days, columns=columns)
    known = price.groupby([price.index.normalize(), price.index.hour]).first().unstack().set_axis(columns, axis=1)
    daily.loc[known.index] = known
    old = pd.DataFrame(20.0, index=pd.date_range("2015-01-05", "2015-12-31", freq="D", name="delivery_date"), columns=columns)
    mix = pd.DataFrame(500.0, index=pd.date_range("2015-01-01", "2025-02-01", freq="MS", name="month"), columns=list(mk.ORDER))
    mix["Gas"] = 2000.0
    mix["total"] = mix.sum(axis=1)
    return daily, old, mix


def make_weather(forecasts):
    """The knock-out's scores, the six places and the clues, in agreement with the forecasts. My model's error is 2 EUR, so a place with a rise of 4% leaves an error of 2.08. Every forecast for a place is a round number: a wind speed of 5 plus its number in the list, radiation of 100 times the hour, and 10 degrees."""
    names = list(tab.PLACES)
    rises = [4.0, 3.0, 2.0, 1.0, 0.5, -0.25]
    scores = pd.DataFrame({"mae_without": [2 * (1 + rise / 100) for rise in rises], "rise_percent": rises,
                           "p_value": [0.0004, 0.01, 0.02, 0.04, 0.3, 0.9], "more_than_chance": [True, True, True, True, False, False],
                           "rank": range(1, 7)}, index=pd.Index(names, name="place"))
    points = pd.DataFrame({"name": names, "role": ["wind", "wind", "sun", "wind", "wind", "sun"],
                           "lat": [52.6, 51.7, 52.1, 53.2, 54.5, 48.1], "lon": [4.0, 3.0, 5.2, 6.6, 9.0, 11.6]})
    hours = pd.date_range(forecasts.index.min() - pd.Timedelta(days=7), forecasts.index.max(), freq="h", name="delivery_time")
    features = pd.DataFrame({"price": 50.0}, index=hours)
    for number, name in enumerate(names):
        features[f"{name}_wind_speed_100m"] = 5.0 + number
        features[f"{name}_shortwave_radiation"] = 100.0 * hours.hour
        features[f"{name}_temperature_2m"] = 10.0
    return scores, points, features


def make_results(profits, forecasts):
    """The saved results the export reads, in agreement with the profits and the forecasts."""
    errors = forecasts[["naive", "lear", "gbm"]].sub(forecasts["price"], axis=0).abs().mean()
    return {"ablation": make_ladder(), "model": pd.DataFrame({"mae": errors}).rename_axis("forecast"),
            "battery": pd.DataFrame({"profit": profits.sum()}).rename_axis("player"), "builder": make_built(profits),
            "market": make_market(forecasts), "weather": make_weather(forecasts)}


def test_totals_that_disagree_stop_the_export_before_any_file_is_written(tmp_path):
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    results = make_results(profits, forecasts)
    results["battery"].loc["gbm", "profit"] += 1.0             # as if Step 7's file came from another run
    results["model"].loc["lear", "mae"] = 5.0                  # and Step 6's file from yet another
    with pytest.raises(AssertionError) as stopped:
        tab.export(results, profits, forecasts, make_plans(forecasts, profits), *make_live(), folder=tmp_path / "data")
    assert "gbm earned EUR 3,200.00 in daily.csv and EUR 3,201.00 in reports/battery_scores.csv" in str(stopped.value)
    assert "lear has an average error of 4.000 in hourly.csv and 5.000 in reports/model_scores.csv" in str(stopped.value)
    assert not (tmp_path / "data").exists()


def make_tables(profits, forecasts, made, scores):
    """The tables the checks look at, by file name."""
    daily, old, mix = make_market(forecasts)
    knocked, points, features = make_weather(forecasts)
    return {"daily.csv": tab.daily_table(profits, forecasts), "hourly.csv": tab.hourly_table(forecasts),
            "live.csv": tab.live_table(made, scores), "plans.csv": tab.plans_table(make_plans(forecasts, profits)),
            "builder.csv": tab.builder_table(make_built(profits)), "price_days.csv": mk.price_days(daily, old),
            "price_months.csv": mk.price_months(daily), "generation.csv": mk.generation_table(mix),
            "places.csv": tab.places_table(knocked, points, 2.0), "weather.csv": tab.weather_table(features.reindex(forecasts.index), points)}


def test_a_table_with_a_hole_in_it_is_named():
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    made, scores = make_live()
    good = make_tables(profits, forecasts, made, scores)
    assert tab.faults(good, make_results(profits, forecasts), scores) == []
    blank = profits.copy()
    blank.iloc[3, 1] = float("nan")
    broken = {
        "daily.csv does not have each day once for each player": (profits, {**good, "daily.csv": good["daily.csv"].iloc[1:]}),
        "daily.csv has a blank profit": (blank, {**good, "daily.csv": tab.daily_table(blank, forecasts)}),
        "hourly.csv does not have 24 hours for each day and player": (profits, {**good, "hourly.csv": good["hourly.csv"].iloc[:-1]}),
        "hourly.csv and daily.csv do not cover the same days. Rerun Step 7's command": (
            profits, {**good, "hourly.csv": tab.hourly_table(make_forecasts(days=41))}),
        "plans.csv does not have 24 hours for each day and player": (profits, {**good, "plans.csv": good["plans.csv"].iloc[:-1]}),
        "plans.csv and daily.csv do not cover the same days. Rerun Step 7's command": (
            profits, {**good, "plans.csv": tab.plans_table(make_plans(make_forecasts(days=41)))}),
        "plans.csv and hourly.csv do not hold the same real price for every hour. Rerun Step 7's command": (
            profits, {**good, "plans.csv": tab.plans_table(make_plans(forecasts + 1.0, profits))}),
        "builder.csv does not have each battery once for each player": (profits, {**good, "builder.csv": good["builder.csv"].iloc[1:]}),
        "builder.csv has a blank profit or a blank share": (
            profits, {**good, "builder.csv": good["builder.csv"].assign(profit_a_year=float("nan"))}),
        "builder.csv has a share above 100%, or perfect foresight at another share than 100%": (
            profits, {**good, "builder.csv": good["builder.csv"].assign(share_of_perfect=1.2)}),
    }
    for phrase, (earned, tables) in broken.items():
        assert phrase in tab.faults(tables, make_results(earned, forecasts), scores)


def test_plans_that_earn_another_profit_than_the_day_shows_are_named():
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    made, scores = make_live()
    richer = profits.copy()
    richer.loc["2025-03-05", "lear"] += 25.0                   # as if battery_plans came from another run than battery_profits
    tables = {**make_tables(profits, forecasts, made, scores), "plans.csv": tab.plans_table(make_plans(forecasts, richer))}
    assert tab.faults(tables, make_results(profits, forecasts), scores) == [
        "lear earned EUR 95.00 on 2025-03-05 in plans.csv and EUR 70.00 in daily.csv (days and players that differ: 1). "
        "Rerun Step 7's command",
        "lear earned EUR 2,825.00 in plans.csv and EUR 2,800.00 in reports/battery_scores.csv. Rerun Step 7's command"]


def test_a_builder_that_played_other_days_or_another_game_is_named():
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    made, scores = make_live()
    tables = make_tables(profits, forecasts, made, scores)
    shorter = {**make_results(profits, forecasts), "builder": make_built(profits.iloc[1:])}
    assert tab.faults(tables, shorter, scores) == ["the builder played 39 days and daily.csv has 40. Rerun python -m src.doe.builder"]
    richer = {**make_results(profits, forecasts), "builder": make_built(profits, times=10.0)}    # every battery earns ten times as much
    assert tab.faults(tables, richer, scores) == [
        "perfect foresight earned EUR 4,000.00 in reports/battery_scores.csv, which is not between the EUR 20,000.00 and the "
        "EUR 80,000.00 of the builder's smallest and largest battery. Rerun python -m src.doe.builder"]


def test_a_live_mark_that_disagrees_with_its_file_is_named():
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    results = make_results(profits, forecasts)
    made, scores = make_live()
    phrase = "live/scores.csv marks a day that has no file, or disagrees with a file about whether it was on time"
    late = scores.copy()
    late.loc["2026-10-26", "on_time"] = True                   # the file says 12:30, half an hour after the auction closed
    assert tab.faults(make_tables(profits, forecasts, made, scores), results, late) == [phrase]
    lost = made.drop(pd.Timestamp("2026-10-26"))               # the mark is there, and the file it was made from is not
    assert tab.faults(make_tables(profits, forecasts, lost, scores), results, scores) == [phrase]


def test_the_files_are_written_the_way_tableau_reads_them(tmp_path):
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    lines = tab.export(make_results(profits, forecasts), profits, forecasts, make_plans(forecasts, profits), *make_live(),
                       folder=tmp_path / "new" / "data")
    folder = tmp_path / "new" / "data"                         # a fresh copy of the repository has no such folder
    assert sorted(path.name for path in folder.iterdir()) == ["builder.csv", "daily.csv", "generation.csv", "hourly.csv", "ladder.csv",
                                                              "live.csv", "places.csv", "plans.csv", "price_days.csv", "price_months.csv",
                                                              "weather.csv"]
    assert lines[0] == f"saved {folder / 'daily.csv'} with 160 rows" and lines[1].endswith("hourly.csv with 3,840 rows")
    assert lines[4] == f"saved {folder / 'plans.csv'} with 3,840 rows" and lines[5] == f"saved {folder / 'builder.csv'} with 160 rows"
    daily = (folder / "daily.csv").read_text().splitlines()
    assert daily[0].startswith("day,player,player_name,profit,profit_perfect,")
    assert daily[1] == "2025-03-01,perfect,Perfect foresight,100.0,100.0,80.0,70.0,50.0,,,"
    assert daily[2] == "2025-03-01,gbm,My model,80.0,100.0,80.0,70.0,50.0,,,"
    assert daily[-1] == "2025-04-09,naive,Same as last week,50.0,100.0,80.0,70.0,50.0,0.5,18250.0,1.0"
    hourly = (folder / "hourly.csv").read_text().splitlines()
    assert hourly[1] == "2025-03-01 00:00:00,2025-03-01,2025-03-01,0,perfect,Real price,41.0,41.0,,,,43.0,37.0,51.0"
    assert hourly[2] == "2025-03-01 00:00:00,2025-03-01,2025-03-01,0,gbm,My model,43.0,41.0,2.0,2.0,10.0,43.0,37.0,51.0"
    live = (folder / "live.csv").read_text().splitlines()
    assert live[1] == "2026-10-24,2026-10-23 09:45:00,135.0,True,True,10.0,20.0,0.75,0.5,200.0,150.0,90.0"
    assert live[2] == "2026-10-25,,,False,False,,,,,,,"
    assert (folder / "ladder.csv").read_text().splitlines()[:2] == ["rung,clue,mae,kind", "1,Same as last week,40.0,baseline"]
    plans = (folder / "plans.csv").read_text().splitlines()
    assert plans[0] == "time,day,hour,player,player_name,price,output_mw,action,shade,cash,action_text"
    assert plans[1] == "2025-03-01 00:00:00,2025-03-01,0,perfect,Perfect foresight,41.0,0.0,idle,idle,0.0,Idle"
    assert plans[14] == "2025-03-01 03:00:00,2025-03-01,3,gbm,My model,44.0,-1.0,buy,gbm buy,-44.0,Buys 1.00 MW"
    builder = (folder / "builder.csv").read_text().splitlines()
    assert builder[0] == "storage_hours,efficiency_percent,fills,wear,player,player_name,profit_a_year,share_of_perfect"
    assert builder[1] == "1,80,1,0,perfect,Perfect foresight,18250.0,1.0"
    assert builder[2] == "1,80,1,0,gbm,My model,14600.0,0.8"
    assert builder[-1] == "4,92,2,20,naive,Same as last week,32850.0,0.5"       # 200 less 20 EUR a day, and half of it
    assert lines[6] == f"saved {folder / 'price_days.csv'} with 2,376 rows" and lines[7].endswith("price_months.csv with 4 rows")
    assert lines[8] == f"saved {folder / 'generation.csv'} with 1,098 rows" and len(lines) == 11
    shown = (folder / "price_days.csv").read_text().splitlines()
    assert shown[0] == ("day,hour,price,price_year_before,price_ten_years_before,day_year_before,day_ten_years_before,day_text,"
                        "year_before_text,ten_years_before_text")
    assert shown[1] == "2025-01-01,0,30.0,30.0,,2024-01-03,,Wed 1 Jan 2025,Wed 3 Jan 2024,"       # ten years earlier is before ENTSO-E's first day
    assert shown[1 + 59 * 24] == "2025-03-01,0,41.0,30.0,20.0,2024-03-02,2015-02-28,Sat 1 Mar 2025,Sat 2 Mar 2024,Sat 28 Feb 2015"
    months = (folder / "price_months.csv").read_text().splitlines()
    assert months == ["month,price_mean,full_month", "2025-01-01,30.0,True", "2025-02-01,30.0,True", "2025-03-01,67.5,True",
                      "2025-04-01,56.5,False"]                                  # 40 plus the hour plus the day, on average
    made = (folder / "generation.csv").read_text().splitlines()
    assert made[0] == "month,year,source,source_order,twh,twh_full_year,twh_part_year,this_year_so_far,percent_so_far,covered"
    assert made[1] == "2015-01-01,2015,Coal,1,0.5,0.5,,False,,January to February 2025"
    assert made[2] == "2015-01-01,2015,Gas,2,2.0,2.0,,False,,January to February 2025"
    assert made[-8].startswith("2025-02-01,2025,Gas,2,2.0,,2.0,True,33.33333333") and made[-1].startswith("2025-02-01,2025,Other,9,0.5,,0.5,True,8.33333333")
    assert lines[9] == f"saved {folder / 'places.csv'} with 6 rows" and lines[10] == f"saved {folder / 'weather.csv'} with 5,760 rows"
    places = (folder / "places.csv").read_text().splitlines()
    assert places[0] == "place,latitude,longitude,mae_full,mae_without,rise_percent,rank,dot_size,p_value,chance"
    assert places[1] == "North Sea off IJmuiden,52.6,4.0,2.0,2.08,4.0,1,4.0,0.0004,The rise is more than chance would explain (p below 0.001)"
    assert places[5] == "Husum (German coast),54.5,9.0,2.0,2.01,0.5,5,0.5,0.3,A rise this small could be chance (p = 0.300)"
    assert places[6] == ("Munich (Bavaria),48.1,11.6,2.0,1.995,-0.25,6,0.0,0.9,"       # below zero: the smallest dot, and plain words
                         "The error did not rise without this place. Nothing here shows that the model needs it (p = 0.900)")
    weather = (folder / "weather.csv").read_text().splitlines()
    assert weather[0] == "time,day,place,wind_speed_100m,shortwave_radiation,temperature_2m"
    assert weather[1] == "2025-03-01 00:00:00,2025-03-01,North Sea off IJmuiden,5.0,0.0,10.0"
    assert weather[2] == "2025-03-01 00:00:00,2025-03-01,North Sea off Zeeland,6.0,0.0,10.0"       # six rows for every hour, one for each place
    assert weather[-1] == "2025-04-09 23:00:00,2025-04-09,Munich (Bavaria),10.0,2300.0,10.0"


def test_a_second_run_writes_the_same_files(tmp_path):
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    results = make_results(profits, forecasts)
    tab.export(results, profits, forecasts, make_plans(forecasts, profits), *make_live(), folder=tmp_path)
    first = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    (tmp_path / "live.csv").write_text("something older\n")
    tab.export(results, profits, forecasts, make_plans(forecasts, profits), *make_live(), folder=tmp_path)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == first


def test_a_market_table_with_a_hole_in_it_is_named():
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    made, scores = make_live()
    results = make_results(profits, forecasts)
    good = make_tables(profits, forecasts, made, scores)
    daily, old, mix = results["market"]
    shown, months, sources = good["price_days.csv"], good["price_months.csv"], good["generation.csv"]
    assert tab.market_faults(good, results) == []
    broken = {
        "price_days.csv does not have 24 prices for each day": {"price_days.csv": shown.iloc[1:]},
        "price_days.csv does not hold the very days of prices_daily, from the first day shown to the last": {            "price_days.csv": shown[shown["day"] != "2025-02-10"]},
        "price_days.csv has a day year before that is not 364 days back, or a price without its day": {
            "price_days.csv": shown.assign(day_year_before=shown["day"] - pd.Timedelta(days=365))},
        "price_days.csv has a day ten years before that is not 3654 days back, or a price without its day": {
            "price_days.csv": shown.assign(price_ten_years_before=20.0)},              # the first five days have no such day
        "price_months.csv has a month twice, a month that is not complete before its last month, or a month whose first day is not "
        "in price_days.csv": {"price_months.csv": months.assign(full_month=False)},
        "price_months.csv has an average that is not the average of that month's prices in price_days.csv": {
            "price_months.csv": months.assign(price_mean=months["price_mean"] + 1)},
        "generation.csv does not have each month once for each of the nine sources": {"generation.csv": sources.iloc[1:]},
        "generation.csv has a month that counts in a full year and in a part year, or in neither": {
            "generation.csv": sources.assign(twh_part_year=sources["twh"])},
        "generation.csv does not add up to CBS's own total in every month. Rerun python -m src.ingest.market": {
            "generation.csv": sources.assign(twh=sources["twh"] * 2)},
        "the percentages of the latest year in generation.csv do not add up to 100": {
            "generation.csv": sources.assign(percent_so_far=sources["percent_so_far"] / 2)},
    }
    for phrase, changed in broken.items():
        assert phrase in tab.market_faults({**good, **changed}, results)
    early = {**results, "market": (daily, old.loc[:"2015-03-31"], mix)}                # the older prices end before 8 April 2015
    assert tab.market_faults(good, early) == ["the older prices stop on 2015-03-31, before the day ten years before the last stored "
                                              "day. Rerun python -m src.ingest.market"]


def test_a_day_entsoe_has_no_prices_for_is_in_neither_market_file_and_that_is_no_fault():
    gone = pd.Timestamp("2025-03-20")                                                   # no prices that day, so no test day 1, 2, 3 or 7 days after it either
    forecasts = make_forecasts(missing=("2025-03-20", "2025-03-21", "2025-03-22", "2025-03-23", "2025-03-27"))
    profits = make_profits(forecasts)
    made, scores = make_live()
    results = make_results(profits, forecasts)
    daily, old, mix = results["market"]
    holed = {**results, "market": (daily.drop(gone), old, mix)}
    tables = {**make_tables(profits, forecasts, made, scores), "price_days.csv": mk.price_days(daily.drop(gone), old),
              "price_months.csv": mk.price_months(daily.drop(gone))}
    assert tab.faults(tables, holed, scores) == []
    shown, months = tables["price_days.csv"], tables["price_months.csv"]
    assert gone not in set(shown["day"]) and shown["day"].nunique() == (daily.index >= "2025-01-01").sum() - 1
    assert list(months["full_month"]) == [True, True, True, False]                      # March is over, with or without that day
    assert tab.market_faults(tables, results) == [                                      # and against a prices_daily that has the day, it is a fault
        "price_days.csv does not hold the very days of prices_daily, from the first day shown to the last"]


def test_the_market_tab_and_the_forecast_tab_must_show_one_price_for_one_hour():
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    made, scores = make_live()
    results = make_results(profits, forecasts)
    dearer = forecasts.copy()
    dearer.loc["2025-03-05 07:00", "price"] += 1.0                                      # as if the forecasts were made from other prices
    tables = {**make_tables(profits, forecasts, made, scores), "hourly.csv": tab.hourly_table(dearer)}
    assert tab.market_faults(tables, results) == [
        "price_days.csv and hourly.csv do not hold the same real price for every hour of the test days (hours that differ or are "
        "missing: 1). prices_daily is not the table the forecasts were made from"]


def test_a_weather_table_with_a_hole_in_it_is_named():
    forecasts = make_forecasts()
    profits = make_profits(forecasts)
    made, scores = make_live()
    results = make_results(profits, forecasts)
    good = make_tables(profits, forecasts, made, scores)
    places, weather = good["places.csv"], good["weather.csv"]
    assert tab.weather_faults(good, results) == []
    broken = {
        "places.csv does not hold the six places once each, ranked 1 to 6": {"places.csv": places.iloc[1:]},
        "places.csv has a rise that is not measured against the model's saved error. Rerun python -m src.models.knockout": {
            "places.csv": places.assign(mae_without=places["mae_without"] + 0.1)},
        "places.csv is not in order of rise, or has a dot smaller than nothing": {"places.csv": places.assign(dot_size=-1.0)},
        "weather.csv does not hold every hour of the test days once for each of the six places, with no blanks. features is not the "
        "table the forecasts were made from": {"weather.csv": weather.iloc[1:]},
        "weather.csv does not hold the forecasts that features holds for each place": {
            "weather.csv": weather.assign(temperature_2m=11.0)},
    }
    for phrase, changed in broken.items():
        assert phrase in tab.weather_faults({**good, **changed}, results)
    blank = weather.copy()
    blank.loc[5, "wind_speed_100m"] = float("nan")                                      # as if features had lost an hour of the test days
    assert "with no blanks" in tab.weather_faults({**good, "weather.csv": blank}, results)[0]


def test_the_weather_table_holds_what_the_model_was_given_for_the_test_hours_only():
    forecasts = make_forecasts()
    knocked, points, features = make_weather(forecasts)
    table = tab.weather_table(features.reindex(forecasts.index), points)
    assert len(table) == 40 * 24 * 6 and table["time"].min() == forecasts.index.min()   # the week before the test days is left out
    assert (table.groupby(["place", "day"]).size() == 24).all() and list(table["place"].unique()) == list(tab.PLACES.values())
    zeeland = table[table["place"] == "North Sea off Zeeland"]
    assert (zeeland["wind_speed_100m"] == 6.0).all() and (zeeland["shortwave_radiation"] == 100.0 * zeeland["time"].dt.hour).all()