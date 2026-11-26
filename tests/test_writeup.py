import json

import pandas as pd
import pytest

import src.report.writeup as wu

PAGE = """# nl-power-battery

<!-- headline:start -->
old headline
<!-- headline:end -->

- A bullet written by hand.

## Results

<!-- scoreboard:start -->
<!-- scoreboard:end -->

Conventions written by hand.
"""


def make_profits(days=10):
    """Daily profits in round numbers: the four players earn 100, 80, 70 and 50 EUR every day, across a new year."""
    index = pd.date_range("2025-12-27", periods=days, freq="D", name="delivery_date")
    return pd.DataFrame({"perfect": 100.0, "gbm": 80.0, "lear": 70.0, "naive": 50.0}, index=index)


def make_results(profits=None, live_days=()):
    """Stand-ins for everything Steps 6 to 9 save as files, in agreement with the profits."""
    totals = (make_profits() if profits is None else profits).sum()
    players = ["perfect", "gbm", "lear", "naive"]
    return {
        "settings": {"name": "trees600_leaves15_l1", "settings": {"n_estimators": 600, "num_leaves": 15, "objective": "l1"},
                     "window": 364, "chosen_on": "2024-09-01 to 2024-12-31", "practice_days": 121, "practice_mae": 17.478},
        "ablation": pd.DataFrame({"mae": [40.0, 30.0, 29.0, 28.0, 14.0], "rmae": [1.0, 0.75, 0.725, 0.7, 0.35],
                                  "rank_hit_rate": [0.6, 0.61, 0.62, 0.63, 0.72]},
                                 index=pd.Index(["naive", "lags", "+calendar", "+load", "+weather"], name="clues")),
        "model": pd.DataFrame({"mae": [40.0, 20.0, 18.0], "rmae": [1.0, 0.5, 0.45], "rank_hit_rate": [0.6, 0.75, 0.72]},
                              index=pd.Index(["naive", "lear", "gbm"], name="forecast")),
        "significance": pd.Series([0.01, 0.99], index=pd.Index(["gbm beats lear", "lear beats gbm"], name="claim"), name="p_value"),
        "battery": pd.DataFrame({"rmae": [0.0, 0.45, 0.5, 1.0], "rank_hit_rate": [1.0, 0.72, 0.75, 0.6],
                                 "profit": [totals[name] for name in players],
                                 "per_mwh_year": [totals[name] / 2 for name in players],
                                 "capture_rate": [totals[name] / totals["perfect"] for name in players],
                                 "losing_days": [0, 1, 2, 3]}, index=pd.Index(players, name="player")),
        "headline": "Over 10 days the gbm forecast captured 80% of what a perfect forecast would have earned.",
        "effects": pd.DataFrame({"effect": [-4000.0, 3000.0, 1500.0, 900.0, 200.0, -100.0],
                                 "low": [-5000.0, 2500.0, 1200.0, 700.0, 100.0, -300.0],
                                 "high": [-3000.0, 3500.0, 1800.0, 1100.0, 300.0, 100.0]},
                                index=pd.Index(["wear", "duration", "forecast", "efficiency", "cycles", "duration x wear"], name="term")),
        "whatif": "For a battery of 1 MW, the profit per year is most sensitive to wear.",
        "live": "Live record: 2 days forecast before the auction closed." if live_days else None,
        "live_days": list(live_days),
    }


def write_results(folder, results):
    """Save the stand-ins the way the earlier commands save the real results."""
    (folder / "config").mkdir()
    (folder / "reports").mkdir()
    (folder / "config/model.json").write_text(json.dumps(results["settings"]))
    results["ablation"].to_csv(folder / "reports/ablation_scores.csv", index_label="clues")
    results["model"].to_csv(folder / "reports/model_scores.csv", index_label="forecast")
    results["significance"].reset_index().to_csv(folder / "reports/model_significance.csv", index=False)
    results["battery"].to_csv(folder / "reports/battery_scores.csv", index_label="player")
    (folder / "reports/battery_headline.txt").write_text(results["headline"] + "\n")
    results["effects"].to_csv(folder / "reports/whatif_effects.csv")
    (folder / "reports/whatif_sentence.txt").write_text(results["whatif"] + "\n")
    if results["live_days"]:
        (folder / "live").mkdir()
        (folder / "live/README.md").write_text("a note for visitors\n")
        (folder / "live/scores.csv").write_text("delivery_date\n")
        (folder / "live/summary.txt").write_text(results["live"] + "\n")
        for day in results["live_days"]:
            (folder / f"live/{day}.csv").write_text("delivery_time\n")


def test_a_missing_result_is_named_with_the_command_that_writes_it(tmp_path):
    write_results(tmp_path, make_results())
    assert wu.missing(folder=tmp_path) == []
    (tmp_path / "reports/battery_scores.csv").unlink()
    (tmp_path / "reports/whatif_sentence.txt").unlink()
    assert wu.missing(folder=tmp_path) == ["reports/battery_scores.csv, written by python -m src.dispatch.battery",
                                           "reports/whatif_sentence.txt, written by python -m src.doe.whatif"]


def test_the_results_come_back_as_they_were_saved(tmp_path):
    results = make_results()
    write_results(tmp_path, results)
    back = wu.read_results(tmp_path)
    assert back["settings"] == results["settings"]
    for name in ("ablation", "model", "battery", "effects"):
        pd.testing.assert_frame_equal(back[name], results[name])
    pd.testing.assert_series_equal(back["significance"], results["significance"])
    assert back["headline"] == results["headline"] and back["whatif"] == results["whatif"]      # without the line break
    assert back["live"] is None and back["live_days"] == []


def test_the_live_record_is_read_when_it_is_there(tmp_path):
    results = make_results(live_days=("2026-11-27", "2026-11-26"))
    write_results(tmp_path, results)
    back = wu.read_results(tmp_path)
    assert back["live"] == results["live"]
    assert back["live_days"] == ["2026-11-26", "2026-11-27"]         # in order; scores.csv and README.md are not days


def test_results_from_different_runs_are_caught():
    profits = make_profits()
    assert wu.disagreements(make_results(profits), profits) == []

    longer = make_profits(days=11)                                   # the table was rebuilt after the report was written
    faults = wu.disagreements(make_results(profits), longer)
    assert len(faults) == 4
    assert faults[1] == ("gbm earned EUR 880.00 in battery_profits and EUR 800.00 in reports/battery_scores.csv. "
                         "Rerun Step 7's command")

    results = make_results(profits)
    results["model"].loc["gbm", "rmae"] = 0.40                       # Step 6 was rerun and Step 7 was not
    assert wu.disagreements(results, profits) == ["gbm has an rmae of 0.400 in reports/model_scores.csv and 0.450 in "
                                                  "reports/battery_scores.csv. Rerun Step 7's command"]

    holed = profits.copy()
    holed.iloc[3, 1] = float("nan")
    assert wu.disagreements(make_results(profits), holed)[0] == "battery_profits has a blank profit"


def test_a_result_with_a_part_missing_is_named():
    profits = make_profits()
    results = make_results(profits)
    results["battery"] = results["battery"].drop(index="lear")
    results["ablation"] = results["ablation"].drop(index="+load")
    results["significance"] = results["significance"].drop("lear beats gbm")
    results["effects"] = results["effects"].drop(index="cycles").drop(columns="low")
    assert wu.disagreements(results, profits.drop(columns="naive")) == [
        "battery_profits has no column for naive",
        "reports/battery_scores.csv has no row for lear",
        "reports/model_significance.csv has no row for 'lear beats gbm'",
        "reports/ablation_scores.csv does not list naive and the four rungs in order",
        "reports/whatif_effects.csv has no row for cycles",
        "reports/whatif_effects.csv has no column for low",
    ]


def test_the_facts_can_be_checked_by_hand():
    profits = make_profits()
    facts = wu.collect(make_results(profits), profits)
    assert facts["days"] == 10 and facts["skipped_days"] == 0
    assert facts["first_day"] == pd.Timestamp("2025-12-27") and facts["last_day"] == pd.Timestamp("2026-01-05")
    assert facts["per_year_perfect"] == pytest.approx(100 * 365) and facts["per_year_gbm"] == pytest.approx(80 * 365)
    assert facts["lead_over_naive"] == pytest.approx(30 * 365) and facts["lead_over_lear"] == pytest.approx(10 * 365)
    assert facts["capture_gbm"] == pytest.approx(0.8) and facts["capture_naive"] == pytest.approx(0.5)
    assert facts["mae_gbm"] == 18.0 and facts["rmae_lear"] == 0.5 and facts["hits_naive"] == 0.6
    assert facts["losing_days_naive"] == 3 and isinstance(facts["losing_days_naive"], int)
    assert facts["best_clue"] == "+weather" and facts["best_clue_gain"] == pytest.approx(0.5)    # from 28 down to 14
    assert facts["model_name"] == "trees600_leaves15_l1" and facts["chosen_on"] == "2024-09-01 to 2024-12-31"
    assert facts["p_gbm_beats_lear"] == 0.01 and facts["p_lear_beats_gbm"] == 0.99
    assert facts["effect_forecast"] == 1500.0 and facts["effect_low_wear"] == -5000.0 and facts["effect_high_cycles"] == 300.0
    assert "effect_duration x wear" not in facts                     # a pair of factors is not a fact
    assert facts["headline"].startswith("Over 10 days") and facts["whatif"].startswith("For a battery")

    long_run = make_profits(days=700)                                # 699 days from the first to the last
    assert wu.collect(make_results(long_run), long_run)["months"] == 23
    holed = profits.drop(profits.index[[3, 4]])                      # two days that Step 4 dropped
    assert wu.collect(make_results(holed), holed)["skipped_days"] == 2


def test_live_facts_appear_only_once_the_record_has_started():
    profits = make_profits()
    quiet = wu.collect(make_results(profits), profits)
    assert quiet["live_days"] == 0 and quiet["live_since"] is None and quiet["live"] is None

    started = wu.collect(make_results(profits, live_days=("2026-11-26", "2026-11-27")), profits)
    assert started["live_days"] == 2
    assert started["live_since"] == pd.Timestamp("2026-11-25")       # a day's page is made on the morning before it
    assert started["live"].startswith("Live record")


def test_the_findings_follow_the_numbers_whichever_way_they_fall():
    profits = make_profits()
    facts = wu.collect(make_results(profits), profits)
    said = wu.findings(facts)
    assert said[0] == ("Over 10 test days the gbm forecast was off by EUR 18.00 per MWh on average, "
                       "against 20.00 for the textbook method and 40.00 for same-as-last-week.")
    assert said[1] == "The gbm forecast is significantly more accurate than the textbook method (p = 0.010)."
    assert said[2] == ("Planned from the gbm forecast, the battery earned 80% of what perfect foresight would have earned. "
                       "The textbook method earned 70% and same-as-last-week 50%.")
    assert said[3] == "The more accurate forecast also earned more: the order is gbm, lear, naive on both counts."
    assert said[4] == ("For this battery the gbm forecast earns EUR 10,950 a year more than same-as-last-week, "
                       "and EUR 3,650 a year more than the textbook method.")
    assert said[5] == "The gbm plans lost money on 1 of 10 days."
    assert said[6] == "On the practice exam the largest single gain came from adding the weather forecast, which cut the error by 50%."
    assert said[7] == facts["whatif"] and len(said) == 8

    behind = {**facts, "p_gbm_beats_lear": 0.99, "p_lear_beats_gbm": 0.01, "rmae_gbm": 0.6, "per_year_gbm": 20000.0,
              "lead_over_naive": 1750.0, "lead_over_lear": -5550.0}
    said = wu.findings(behind)
    assert said[1] == "The textbook method is significantly more accurate than the gbm forecast (p = 0.010)."
    assert said[3] == "The more accurate forecast also earned more: the order is lear, gbm, naive on both counts."
    assert said[4].endswith("EUR 1,750 a year more than same-as-last-week, and EUR 5,550 a year less than the textbook method.")

    level = {**facts, "p_gbm_beats_lear": 0.3, "p_lear_beats_gbm": 0.7, "per_year_gbm": 25000.0}
    said = wu.findings(level)
    assert said[1] == "The difference in accuracy between the gbm forecast and the textbook method is not statistically significant."
    assert said[3] == ("Accuracy and money do not agree: by error the order is gbm, lear, naive, "
                       "and by profit it is lear, gbm, naive.")

    assert wu.findings({**facts, "live": "Live record: 2 days."})[-1] == "Live record: 2 days."


def test_the_running_total_ends_at_each_players_total():
    totals = wu.running_total(make_profits().iloc[::-1])             # handed over back to front on purpose
    assert list(totals.columns) == ["perfect", "gbm", "lear", "naive"] and totals.index.is_monotonic_increasing
    assert totals.iloc[0].tolist() == [100, 80, 70, 50] and totals.iloc[-1].tolist() == [1000, 800, 700, 500]


def test_labels_that_would_sit_on_each_other_are_lifted_apart():
    assert wu.spread([10.0, 50.0, 90.0], gap=5) == [10.0, 50.0, 90.0]                   # far apart: left alone
    assert wu.spread([50.0, 10.0, 51.0, 52.0], gap=5) == [50.0, 10.0, 55.0, 60.0]       # close: lifted, in the order given


def test_the_chart_has_one_line_per_player_and_is_saved_as_a_picture(tmp_path):
    figure = wu.draw_chart(make_profits() * 1000, tmp_path / "reports/chart.png")
    axis = figure.axes[0]
    lines = axis.get_lines()
    assert [line.get_label() for line in lines] == list(wu.PLAYERS.values())
    assert [line.get_color() for line in lines] == [wu.COLOURS[name] for name in wu.PLAYERS]
    assert [line.get_ydata()[-1] for line in lines] == [1000, 800, 700, 500]            # thousand EUR
    assert [note.get_text() for note in axis.texts] == ["perfect: EUR 1,000k", "gbm: EUR 800k", "lear: EUR 700k", "naive: EUR 500k"]
    assert (tmp_path / "reports/chart.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    close = make_profits() * 1000
    close["lear"] = close["gbm"] - 1                                                    # two lines that end together
    heights = [note.xyann[1] for note in wu.draw_chart(close).axes[0].texts]
    assert heights[1] - heights[2] > 50                                                 # their labels are kept apart


def test_the_scoreboard_has_a_row_per_player_in_plain_words():
    profits = make_profits()
    rows = wu.blocks(wu.collect(make_results(profits), profits))["scoreboard"].splitlines()
    assert rows[0].startswith("| Who plans the battery |") and rows[1] == "| --- | --- | --- | --- | --- |"
    assert rows[2] == "| Perfect foresight | 0% | 100% | EUR&nbsp;36,500 | ██████████&nbsp;100% |"     # &nbsp; is a space that holds
    assert rows[3] == "| **My model (gbm)** | **45%** | **72%** | **EUR&nbsp;29,200** | **████████&nbsp;80%** |"      # the one row in bold
    assert rows[4] == "| Textbook method (lear) | 50% | 75% | EUR&nbsp;25,550 | ███████&nbsp;70% |"
    assert rows[5] == "| Same as last week (naive) | 100% | 60% | EUR&nbsp;18,250 | █████&nbsp;50% |"
    assert rows[-1] == ("10 test days, 27 December 2025 to 5 January 2026. Days skipped for missing data: 0. Every plan was "
                        "made the day before and paid at the real price. Average error in EUR per MWh: gbm 18.00, lear 20.00, "
                        "naive 40.00.")


def test_a_bar_has_a_block_for_every_tenth():
    values = (0.0, 0.04, 0.05, 0.5, 0.849, 0.85, 1.0, 1.3, -0.2)     # rounded to the nearest tenth, never below 0 or above 10
    assert [len(wu.bar(value)) for value in values] == [0, 0, 1, 5, 8, 9, 10, 10, 0]
    assert wu.bar(0.3) == "███" and wu.bar(0.5, blocks=4) == "██"


def test_the_what_if_table_lists_the_factors_with_the_strongest_first():
    profits = make_profits()
    results = make_results(profits)
    results["effects"] = results["effects"].iloc[::-1]               # handed over weakest first on purpose
    assert wu.blocks(wu.collect(results, profits))["factors"].splitlines() == [
        "| What changes | Profit a year changes by | 90% interval |",
        "| --- | --- | --- |",
        "| From EUR 0 to EUR 20 of wear per MWh moved | -EUR&nbsp;4,000 | -EUR&nbsp;5,000 to -EUR&nbsp;3,000 |",
        "| From 1 to 4 hours of storage | +EUR&nbsp;3,000 | +EUR&nbsp;2,500 to +EUR&nbsp;3,500 |",
        "| From the same-as-last-week forecast to my model | +EUR&nbsp;1,500 | +EUR&nbsp;1,200 to +EUR&nbsp;1,800 |",
        "| From 80% to 92% efficiency | +EUR&nbsp;900 | +EUR&nbsp;700 to +EUR&nbsp;1,100 |",
        "| From 1 to 2 fills a day | +EUR&nbsp;200 | +EUR&nbsp;100 to +EUR&nbsp;300 |",
    ]                                                                # the pair of factors is left out


def test_the_other_parts_are_the_sentences_already_saved():
    profits = make_profits()
    results = make_results(profits)
    parts = wu.blocks(wu.collect(results, profits))
    assert list(parts) == ["headline", "scoreboard", "whatif", "factors", "live"]
    assert parts["headline"] == (f"**{results['headline']}**\n\n"
                                 "![Running total of profit for the four players](reports/writeup_profit.png)")
    assert parts["whatif"] == results["whatif"]
    assert parts["live"] == "The live record starts once the first live forecast has been scored."

    started = make_results(profits, live_days=("2026-11-26",))
    assert wu.blocks(wu.collect(started, profits))["live"] == started["live"]


def test_only_the_text_between_marker_lines_changes():
    text, filled = wu.fill(PAGE, {"headline": "NEW HEADLINE", "scoreboard": "NEW TABLE", "whatif": "not on this page"})
    assert filled == ["headline", "scoreboard"]
    assert "<!-- headline:start -->\nNEW HEADLINE\n<!-- headline:end -->" in text
    assert "<!-- scoreboard:start -->\nNEW TABLE\n<!-- scoreboard:end -->" in text
    assert "old headline" not in text and "not on this page" not in text
    untouched = [line for line in PAGE.splitlines() if line != "old headline"]
    assert [line for line in text.splitlines() if line not in ("NEW HEADLINE", "NEW TABLE")] == untouched
    assert text.endswith("Conventions written by hand.\n")


def test_filling_a_page_twice_changes_nothing_more():
    parts = {"headline": "A sentence.\n\nA picture.", "scoreboard": "A table."}
    once, _ = wu.fill(PAGE, parts)
    twice, filled = wu.fill(once, parts)
    assert twice == once and filled == ["headline", "scoreboard"]


def test_marker_lines_that_are_broken_stop_the_fill():
    pair = "<!-- scoreboard:start -->\n<!-- scoreboard:end -->"
    broken_pages = [PAGE.replace("<!-- headline:end -->", ""),                                   # an end is missing
                    PAGE + "<!-- headline:start -->\n<!-- headline:end -->\n",                   # a pair appears twice
                    PAGE.replace(pair, "<!-- scoreboard:end -->\n<!-- scoreboard:start -->")]    # the wrong way round
    for page in broken_pages:
        with pytest.raises(AssertionError, match="marker lines"):
            wu.fill(page, {"headline": "x", "scoreboard": "y"})


def test_a_figure_is_a_fact_as_it_reads_in_a_sentence():
    profits = make_profits()
    texts = wu.figures(wu.collect(make_results(profits), profits))
    assert texts["days"] == "10" and texts["first_day"] == "27 December 2025" and texts["live_since"] == "not yet"
    assert texts["capture_gbm"] == "80%" and texts["rmae_lear"] == "50%" and texts["best_clue_gain"] == "50%"
    assert texts["per_year_gbm"] == "EUR 29,200" and texts["lead_over_lear"] == "EUR 3,650" and texts["effect_wear"] == "EUR -4,000"
    assert texts["mae_gbm"] == "18.00" and texts["p_gbm_beats_lear"] == "0.010" and texts["best_clue"] == "the weather forecast"
    assert texts["model_name"] == "trees600_leaves15_l1" and texts["losing_days_naive"] == "3"
    assert not {"headline", "whatif", "live"} & set(texts)            # a whole sentence is a part, not a figure

    long_run = make_profits(days=1200)
    assert wu.figures(wu.collect(make_results(long_run), long_run))["days"] == "1,200"
    started = wu.collect(make_results(profits, live_days=("2026-11-26",)), profits)
    assert wu.figures(started)["live_since"] == "25 November 2026" and wu.figures(started)["live_days"] == "1"


def test_only_the_text_inside_a_figure_changes():
    page = ("# A page\n\nOver <!--days-->?<!--/--> days it kept <!--capture_gbm-->?<!--/--> of the profit.\n\n"
            "| <!--per_year_gbm--><!--/--> | **<!--days-->?<!--/-->** |\n| --- | --- |\n| a year | days |\n\n"
            "- **Found.** It earned <!--per_year_gbm-->an old number<!--/--> a year.\n\n"
            "<!-- scoreboard:start -->\n<!-- scoreboard:end -->\n")
    texts = {"days": "10", "capture_gbm": "80%", "per_year_gbm": "EUR 29,200", "not_on_the_page": "x"}
    text, written = wu.fill_figures(page, texts)
    assert "Over <!--days-->10<!--/--> days it kept <!--capture_gbm-->80%<!--/--> of the profit." in text
    assert "| <!--per_year_gbm-->EUR 29,200<!--/--> | **<!--days-->10<!--/-->** |" in text
    assert written == [(3, "days", "?", "10"), (3, "capture_gbm", "?", "80%"), (5, "per_year_gbm", "", "EUR 29,200"),
                       (5, "days", "?", "10"), (9, "per_year_gbm", "an old number", "EUR 29,200")]
    assert wu.FIGURE.sub("", text) == wu.FIGURE.sub("", page)         # every character outside a pair is as it was

    again, rewritten = wu.fill_figures(text, texts)                   # a second fill changes nothing more
    assert again == text and all(old == new for _, _, old, new in rewritten)


def test_a_figure_that_is_broken_stops_the_fill():
    texts = {"days": "10"}
    broken = {"Over <!--days-->? days.": "on one line",                           # no end
              "Over ?<!--/--> days.": "on one line",                              # no name
              "Over <!--days-->\n?<!--/--> days.": "on one line",                 # split over two lines
              "Over <!--days-->?<!--days-->?<!--/--> days.": "on one line",       # two names and one end
              "Over <!--dayz-->?<!--/--> days.": "no figure called dayz",         # a name that does not exist
              "<!--days-->?<!--/--> days.": "must not open a line",               # GitHub would show the line unformatted
              "- <!--days-->?<!--/--> days.": "must not open a line",
              "1. <!--days-->?<!--/--> days.": "must not open a line",
              "Words that run on\n  <!--days-->?<!--/--> days.": "must not open a line"}
    for page, message in broken.items():
        with pytest.raises(AssertionError, match=message):
            wu.fill_figures(page, texts)
    with pytest.raises(AssertionError, match="README.md, line 3: there is no figure called dayz"):
        wu.fill_figures("# Title\n\nOver <!--dayz-->?<!--/--> days.", texts, "README.md")
    fine = "**<!--days-->?<!--/-->** days.\n| <!--days-->?<!--/--> |\n<!-- live:start -->\n<!-- live:end -->\n"
    assert wu.fill_figures(fine, texts)[0].count("10") == 2           # bold, a table cell and marker lines are all allowed


def test_the_cv_line_names_the_numbers_and_mentions_live_only_when_true():
    profits = make_profits(days=700)
    line = wu.cv_line(wu.collect(make_results(profits), profits))
    assert line == ("Built a day-ahead price forecast for the Dutch power market (rMAE 0.45 against a published benchmark's 0.50) "
                    "and a battery dispatch optimiser that captured 80% of perfect-foresight value over 23 months.")
    live = wu.cv_line(wu.collect(make_results(profits, live_days=("2026-11-26",)), profits))
    assert live == line + " Running live daily since 25 November 2026."


def test_the_crib_sheet_holds_the_findings_the_figures_and_the_factors():
    profits = make_profits()
    results = make_results(profits)
    facts = wu.collect(results, profits)
    page = wu.facts_page(wu.figures(facts), wu.findings(facts), wu.blocks(facts)["factors"])
    assert "- The gbm plans lost money on 1 of 10 days." in page
    assert "| days | 10 |" in page and "| first_day | 27 December 2025 |" in page and "| live_since | not yet |" in page
    assert "| rmae_gbm | 45% |" in page and "| per_year_gbm | EUR 29,200 |" in page       # each as a sentence would show it
    assert "as in `<!--days-->?<!--/-->`" in page                    # how to ask for one
    assert "| From EUR 0 to EUR 20 of wear per MWh moved | -EUR&nbsp;4,000 | -EUR&nbsp;5,000 to -EUR&nbsp;3,000 |" in page
    assert "duration x wear" not in page                             # pairs of factors are left out
    assert "| headline |" not in page                                # a sentence is not a figure
    assert page.endswith("|\n")