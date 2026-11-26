"""write it up. Gather every saved result into one set of facts, draw the one chart, and write the numbers into the README: whole parts between marker lines, and single figures inside your own sentences.

Run with:  python -m src.report.writeup
"""
import json
import os
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

NEEDS = {                                     # each file the write-up reads, and the command that writes it
    "config/model.json": "python -m src.models.gbm (its first run)",
    "reports/ablation_scores.csv": "python -m src.models.gbm (its first run)",
    "reports/model_scores.csv": "python -m src.models.gbm (its second run)",
    "reports/model_significance.csv": "python -m src.models.gbm (its second run)",
    "reports/battery_scores.csv": "python -m src.dispatch.battery",
    "reports/battery_headline.txt": "python -m src.dispatch.battery",
    "reports/whatif_effects.csv": "python -m src.doe.whatif",
    "reports/whatif_sentence.txt": "python -m src.doe.whatif",
}
LIVE = "live"                                 # Step 9's public record: read when it is there, never required
PLAYERS = {                                   # each player of Step 7, and what a stranger should call it
    "perfect": "Perfect foresight",
    "gbm": "My model (gbm)",
    "lear": "Textbook method (lear)",
    "naive": "Same as last week (naive)",
}
FORECASTS = ("gbm", "lear", "naive")          # the players that are forecasts
RUNGS = {                                     # each rung of Step 6's ladder, and the clue it adds
    "lags": "past prices",
    "+calendar": "the calendar",
    "+load": "the load forecast",
    "+weather": "the weather forecast",
}
FACTORS = {                                   # each factor of Step 8 with its two levels in words: keep them in step with LEVELS there
    "duration": "From 1 to 4 hours of storage",
    "efficiency": "From 80% to 92% efficiency",
    "wear": "From EUR 0 to EUR 20 of wear per MWh moved",
    "cycles": "From 1 to 2 fills a day",
    "forecast": "From the same-as-last-week forecast to my model",
}
ALPHA = 0.05                                  # below this p-value a difference counts as significant, as in Step 6
MINE = "gbm"                                  # the player whose row of the scoreboard is in bold
COLUMNS = ("Who plans the battery", "Forecast error (naive = 100%)", "Cheapest and dearest hours found",
           "Profit a year", "Share of the perfect profit")                     # the scoreboard's headings
FACTOR_COLUMNS = ("What changes", "Profit a year changes by", "90% interval")  # the what-if table's headings
BLOCKS = 10                                   # a bar in the scoreboard is this many blocks long at 100%
PAGES = {"README.md": ("scoreboard",), "SUMMARY.md": ()}    # the pages to fill, and the parts each must have
MARK = "<!-- {name}:{edge} -->"               # a marker line: invisible on GitHub, and code writes a whole part between a pair
FIGURE = re.compile(r"<!--(\w+)-->(.*?)<!--/-->")     # a figure inside a sentence: code writes only the text between this pair
CHART = "reports/writeup_profit.png"          # the one chart
FACTS = "reports/writeup_facts.md"            # the crib sheet
CV = "reports/writeup_cv_line.txt"            # one line for the CV
SLACK = 0.01                                  # EUR: two totals closer than this are the same total
COLOURS = {"perfect": "#666666", "gbm": "#257de0", "lear": "#f47230", "naive": "#00b894"}
INK, QUIET, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"


def missing(needs=NEEDS, folder="."):
    """The needed files that are not there, each with the command that writes it. An empty list means none."""
    return [f"{path}, written by {command}" for path, command in needs.items() if not (Path(folder) / path).exists()]


def read_results(folder="."):
    """Everything the earlier steps saved as files, as one dict of tables, sentences and settings."""
    base = Path(folder)
    summary = base / LIVE / "summary.txt"
    return {
        "settings": json.loads((base / "config/model.json").read_text()),
        "ablation": pd.read_csv(base / "reports/ablation_scores.csv", index_col="clues"),
        "model": pd.read_csv(base / "reports/model_scores.csv", index_col="forecast"),
        "significance": pd.read_csv(base / "reports/model_significance.csv", index_col="claim")["p_value"],
        "battery": pd.read_csv(base / "reports/battery_scores.csv", index_col="player"),
        "headline": (base / "reports/battery_headline.txt").read_text().strip(),
        "effects": pd.read_csv(base / "reports/whatif_effects.csv", index_col="term"),
        "whatif": (base / "reports/whatif_sentence.txt").read_text().strip(),
        "live": summary.read_text().strip() if summary.exists() else None,
        "live_days": sorted(path.stem for path in (base / LIVE).glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9].csv")),
    }


def disagreements(results, profits, slack=SLACK):
    """The ways the saved results fail to belong together, as a list of phrases. An empty list means none."""
    model, battery, ablation = results["model"], results["battery"], results["ablation"]
    absent = [f"battery_profits has no column for {name}" for name in PLAYERS if name not in profits.columns]
    absent += [f"reports/battery_scores.csv has no row for {name}" for name in PLAYERS if name not in battery.index]
    absent += [f"reports/model_scores.csv has no row for {name}" for name in FORECASTS if name not in model.index]
    absent += [f"reports/model_significance.csv has no row for '{claim}'"
               for claim in ("gbm beats lear", "lear beats gbm") if claim not in results["significance"].index]
    if list(ablation.index) != ["naive", *RUNGS]:
        absent.append("reports/ablation_scores.csv does not list naive and the four rungs in order")
    absent += [f"reports/whatif_effects.csv has no row for {term}" for term in FACTORS if term not in results["effects"].index]
    absent += [f"reports/whatif_effects.csv has no column for {name}"
               for name in ("effect", "low", "high") if name not in results["effects"].columns]
    if absent:
        return absent
    found = []
    if profits[list(PLAYERS)].isna().any().any():
        found.append("battery_profits has a blank profit")
    for name in FORECASTS:
        if abs(model.loc[name, "rmae"] - battery.loc[name, "rmae"]) > 1e-6:
            found.append(f"{name} has an rmae of {model.loc[name, 'rmae']:.3f} in reports/model_scores.csv and "
                         f"{battery.loc[name, 'rmae']:.3f} in reports/battery_scores.csv. Rerun Step 7's command")
    for name in PLAYERS:
        if abs(profits[name].sum() - battery.loc[name, "profit"]) > slack:
            found.append(f"{name} earned EUR {profits[name].sum():,.2f} in battery_profits and "
                         f"EUR {battery.loc[name, 'profit']:,.2f} in reports/battery_scores.csv. Rerun Step 7's command")
    return found


def collect(results, profits):
    """Every number and sentence the write-up uses, as one flat dict. Nothing in the write-up comes from anywhere else."""
    days = profits.index
    battery, ladder = results["battery"], results["ablation"]["mae"]
    facts = {
        "days": len(days),
        "first_day": days.min(),
        "last_day": days.max(),
        "skipped_days": (days.max() - days.min()).days + 1 - len(days),
        "months": round((days.max() - days.min()).days / 30.44),
        "model_name": results["settings"]["name"],
        "chosen_on": results["settings"]["chosen_on"],
        "p_gbm_beats_lear": float(results["significance"]["gbm beats lear"]),
        "p_lear_beats_gbm": float(results["significance"]["lear beats gbm"]),
    }
    for name in FORECASTS:
        facts[f"mae_{name}"] = float(results["model"].loc[name, "mae"])
    for name in PLAYERS:
        facts[f"rmae_{name}"] = float(battery.loc[name, "rmae"])
        facts[f"hits_{name}"] = float(battery.loc[name, "rank_hit_rate"])
        facts[f"capture_{name}"] = float(battery.loc[name, "capture_rate"])
        facts[f"losing_days_{name}"] = int(battery.loc[name, "losing_days"])
        facts[f"per_year_{name}"] = float(profits[name].sum() / len(days) * 365)
    facts["lead_over_naive"] = facts["per_year_gbm"] - facts["per_year_naive"]
    facts["lead_over_lear"] = facts["per_year_gbm"] - facts["per_year_lear"]
    gains = (1 - ladder / ladder.shift(1)).loc[list(RUNGS)]        # how much each rung cut the error of the rung below
    facts["best_clue"] = gains.idxmax()
    facts["best_clue_gain"] = float(gains.max())
    for term in FACTORS:                                           # what each factor does to the profit a year, low to high
        facts[f"effect_{term}"] = float(results["effects"].loc[term, "effect"])
        facts[f"effect_low_{term}"] = float(results["effects"].loc[term, "low"])
        facts[f"effect_high_{term}"] = float(results["effects"].loc[term, "high"])
    facts["live_days"] = len(results["live_days"])
    facts["live_since"] = pd.Timestamp(results["live_days"][0]) - pd.Timedelta(days=1) if results["live_days"] else None
    facts["headline"] = results["headline"]
    facts["whatif"] = results["whatif"]
    facts["live"] = results["live"]
    return facts


def euro(value):
    """An amount in whole euros, such as EUR 12,345."""
    return f"EUR {value:,.0f}"


def share(value):
    """A fraction as a whole percentage, such as 81%."""
    return f"{value:.0%}"


def day_words(day):
    """A date in words, such as 1 January 2025."""
    return f"{day.day} {day:%B %Y}"


def findings(facts, alpha=ALPHA):
    """What the numbers say, as plain sentences that stay true whichever way the numbers fall."""
    f = facts
    said = [f"Over {f['days']} test days the gbm forecast was off by EUR {f['mae_gbm']:.2f} per MWh on average, "
            f"against {f['mae_lear']:.2f} for the textbook method and {f['mae_naive']:.2f} for same-as-last-week."]
    if f["p_gbm_beats_lear"] < alpha:
        said.append(f"The gbm forecast is significantly more accurate than the textbook method (p = {f['p_gbm_beats_lear']:.3f}).")
    elif f["p_lear_beats_gbm"] < alpha:
        said.append(f"The textbook method is significantly more accurate than the gbm forecast (p = {f['p_lear_beats_gbm']:.3f}).")
    else:
        said.append("The difference in accuracy between the gbm forecast and the textbook method is not statistically significant.")
    said.append(f"Planned from the gbm forecast, the battery earned {share(f['capture_gbm'])} of what perfect foresight would have earned. "
                f"The textbook method earned {share(f['capture_lear'])} and same-as-last-week {share(f['capture_naive'])}.")
    by_accuracy = sorted(FORECASTS, key=lambda name: f[f"rmae_{name}"])
    by_money = sorted(FORECASTS, key=lambda name: -f[f"per_year_{name}"])
    if by_accuracy == by_money:
        said.append(f"The more accurate forecast also earned more: the order is {', '.join(by_accuracy)} on both counts.")
    else:
        said.append(f"Accuracy and money do not agree: by error the order is {', '.join(by_accuracy)}, and by profit it is {', '.join(by_money)}.")
    more = {True: "more", False: "less"}
    said.append(f"For this battery the gbm forecast earns {euro(abs(f['lead_over_naive']))} a year {more[f['lead_over_naive'] >= 0]} "
                f"than same-as-last-week, and {euro(abs(f['lead_over_lear']))} a year {more[f['lead_over_lear'] >= 0]} than the textbook method.")
    said.append(f"The gbm plans lost money on {f['losing_days_gbm']} of {f['days']} days.")
    said.append(f"On the practice exam the largest single gain came from adding {RUNGS[f['best_clue']]}, "
                f"which cut the error by {share(f['best_clue_gain'])}.")
    said.append(f["whatif"])
    if f["live"]:
        said.append(f["live"])
    return said


def running_total(profits):
    """Each player's profit so far, day by day, in EUR."""
    return profits[list(PLAYERS)].sort_index().cumsum()


def spread(heights, gap):
    """Lift label heights until each is at least `gap` above the one below it. Returned in the order given."""
    placed = list(heights)
    order = sorted(range(len(placed)), key=lambda spot: placed[spot])
    for below, above in zip(order, order[1:]):
        placed[above] = max(placed[above], placed[below] + gap)
    return placed


def draw_chart(profits, path=None):
    """The one chart: each player's running total of profit in thousand EUR. Returns the figure, and saves it when given a path."""
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure

    totals = running_total(profits) / 1000
    figure = Figure(figsize=(8, 4.5), dpi=150, facecolor=SURFACE)
    axis = figure.subplots()
    for name, label in PLAYERS.items():
        axis.plot(totals.index, totals[name], color=COLOURS[name], linewidth=2, label=label,
                  solid_capstyle="round", solid_joinstyle="round")

    ends = [float(totals[name].iloc[-1]) for name in PLAYERS]
    low, high = axis.get_ylim()
    heights = spread(ends, gap=0.07 * (high - low))
    axis.set_ylim(low, max(high, max(heights) + 0.04 * (high - low)))
    for name, end, height in zip(PLAYERS, ends, heights):      # the total at the end of each line, with a thin leader
        axis.annotate(f"{name}: EUR {end:,.0f}k", xy=(totals.index[-1], end), xytext=(1.03, height),
                      textcoords=("axes fraction", "data"), va="center", fontsize=9, color=INK,
                      arrowprops={"arrowstyle": "-", "color": QUIET, "linewidth": 0.6})

    locator = AutoDateLocator()
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    axis.set_title("Running total of profit over the test period", loc="left", fontsize=11, fontweight="bold", color=INK)
    axis.set_ylabel("thousand EUR", color=QUIET, fontsize=9)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=QUIET, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.set_facecolor(SURFACE)
    axis.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    figure.subplots_adjust(left=0.08, right=0.78, top=0.92, bottom=0.1)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, facecolor=SURFACE)
    return figure


def change(value):
    """A change in whole euros with its sign, such as +EUR 1,517 or -EUR 800."""
    return f"{'-' if value < 0 else '+'}EUR {abs(value):,.0f}"


def bar(value, blocks=BLOCKS):
    """A fraction as a row of solid blocks, `blocks` of them at 100%, so that a table can be read at a glance."""
    return "█" * min(blocks, max(0, int(value * blocks + 0.5)))


def tight(text):
    """A text that a narrow table must not break in two, such as an amount: its spaces become spaces that hold."""
    return text.replace(" ", "&nbsp;")


def table_row(cells):
    """One row of a Markdown table."""
    return "| " + " | ".join(cells) + " |"


def blocks(facts, chart=CHART):
    """The parts of a page that code writes whole, by name."""
    f = facts
    rows = [table_row(COLUMNS), table_row(["---"] * len(COLUMNS))]
    for name, label in PLAYERS.items():
        cells = [label, share(f[f"rmae_{name}"]), share(f[f"hits_{name}"]), tight(euro(f[f"per_year_{name}"])),
                 tight(f"{bar(f[f'capture_{name}'])} {share(f[f'capture_{name}'])}".strip())]
        rows.append(table_row([f"**{cell}**" for cell in cells] if name == MINE else cells))
    note = (f"{f['days']} test days, {day_words(f['first_day'])} to {day_words(f['last_day'])}. "
            f"Days skipped for missing data: {f['skipped_days']}. "
            "Every plan was made the day before and paid at the real price. Average error in EUR per MWh: "
            + ", ".join(f"{name} {f[f'mae_{name}']:.2f}" for name in FORECASTS) + ".")
    factors = [table_row(FACTOR_COLUMNS), table_row(["---"] * len(FACTOR_COLUMNS))]
    for term in sorted(FACTORS, key=lambda term: -abs(f[f"effect_{term}"])):       # the one that moves the profit most first
        factors.append(table_row([FACTORS[term], tight(change(f[f"effect_{term}"])),
                                  f"{tight(change(f[f'effect_low_{term}']))} to {tight(change(f[f'effect_high_{term}']))}"]))
    return {
        "headline": f"**{f['headline']}**\n\n![Running total of profit for the four players]({chart})",
        "scoreboard": "\n".join(rows) + "\n\n" + note,
        "whatif": f["whatif"],
        "factors": "\n".join(factors),
        "live": f["live"] or "The live record starts once the first live forecast has been scored.",
    }


def fill(text, parts):
    """Put each part between its pair of marker lines. Returns (the new text, the names filled). Nothing outside a pair changes."""
    filled = []
    for name, part in parts.items():
        start, end = MARK.format(name=name, edge="start"), MARK.format(name=name, edge="end")
        if start not in text and end not in text:
            continue
        assert text.count(start) == 1 and text.count(end) == 1 and text.index(start) < text.index(end), \
            f"the marker lines for '{name}' must appear once each, the start before the end"
        before, rest = text.split(start)
        after = rest.split(end)[1]
        text = f"{before}{start}\n{part}\n{end}{after}"
        filled.append(name)
    return text, filled


def figures(facts):
    """Each fact as the text that stands for it in a sentence, by name. The whole sentences are parts, so they are left out."""
    texts = {}
    for name, value in facts.items():
        if name in ("headline", "whatif", "live"):
            continue
        if value is None:
            texts[name] = "not yet"                                    # the live record has not started
        elif isinstance(value, pd.Timestamp):
            texts[name] = day_words(value)
        elif name == "best_clue":
            texts[name] = RUNGS[value]
        elif name.startswith(("per_year_", "lead_over_", "effect_")):
            texts[name] = euro(value)
        elif name.startswith(("rmae_", "hits_", "capture_")) or name == "best_clue_gain":
            texts[name] = share(value)
        elif name.startswith("mae_"):
            texts[name] = f"{value:.2f}"
        elif name.startswith("p_"):
            texts[name] = f"{value:.3f}"
        else:
            texts[name] = f"{value:,}" if isinstance(value, int) else str(value)
    return texts


def fill_figures(text, texts, page="the page"):
    """Put each figure's text between its pair, as in <!--days-->689<!--/-->. Returns (the new text, a list of (line, name, old text, new text)). Nothing outside a pair changes."""
    lines, written = text.split("\n"), []
    for number, line in enumerate(lines, start=1):
        pairs = FIGURE.findall(line)
        where = f"{page}, line {number}"
        assert len(re.findall(r"<!--\w+-->", line)) == len(pairs) == line.count("<!--/-->"), \
            f"{where}: a figure needs its name, a text and its end on one line, as in <!--days-->689<!--/-->"
        unknown = [name for name, _ in pairs if name not in texts]
        assert not unknown, f"{where}: there is no figure called {', '.join(unknown)}. Every name is listed in {FACTS}"
        assert not re.match(r"(?:\s|>|[-*+]\s|\d+[.)]\s)*<!--\w+-->", line), \
            f"{where}: a figure must not open a line or a bullet, or GitHub shows the rest of that line as plain text. Put words before it"
        written += [(number, name, old, texts[name]) for name, old in pairs]
        lines[number - 1] = FIGURE.sub(lambda pair: f"<!--{pair[1]}-->{texts[pair[1]]}<!--/-->", line)
    return "\n".join(lines), written


def cv_line(facts):
    """One line for a CV, in the wording of the project brief, with the real numbers in it."""
    f = facts
    line = (f"Built a day-ahead price forecast for the Dutch power market (rMAE {f['rmae_gbm']:.2f} against a published "
            f"benchmark's {f['rmae_lear']:.2f}) and a battery dispatch optimiser that captured {share(f['capture_gbm'])} "
            f"of perfect-foresight value over {f['months']} months.")
    if f["live_since"] is not None:
        line += f" Running live daily since {day_words(f['live_since'])}."
    return line


def facts_page(texts, said, factors):
    """The crib sheet: every finding, every figure by name and the what-if table on one page, for writing the words by hand."""
    lines = ["# Facts for the write-up", "",
             "Written by `python -m src.report.writeup`. Do not edit this file: run the command again.", "",
             "## What the numbers say", ""]
    lines += [f"- {sentence}" for sentence in said]
    lines += ["", "## Every figure, by name", "",
              "To put a figure in a sentence of `README.md` or `SUMMARY.md`, write its name and an end around any text, "
              "as in `<!--days-->?<!--/-->`. The command replaces the text between the two.", "",
              "| Name | Text |", "| --- | --- |"]
    lines += [f"| {name} | {text} |" for name, text in texts.items()]
    lines += ["", "## What-if: profit a year when one thing changes", "", factors]
    return "\n".join(lines) + "\n"


def read_profits(engine):
    """Read the daily profits saved by Step 7, with delivery_date as the index."""
    table = pd.read_sql_table("battery_profits", engine, index_col="delivery_date")
    table.index = pd.to_datetime(table.index)
    return table.sort_index()


def main():
    load_dotenv()
    gaps = missing()
    assert not gaps, "results are missing. Run the earlier commands first:\n  " + "\n  ".join(gaps)
    engine = create_engine(os.environ["DATABASE_URL"])
    results = read_results()
    profits = read_profits(engine)
    faults = disagreements(results, profits)
    assert not faults, "the saved results do not belong together:\n  " + "\n  ".join(faults)

    facts = collect(results, profits)
    said = findings(facts)
    parts = blocks(facts)
    texts = figures(facts)
    pages = {}
    for page, required in PAGES.items():
        path = Path(page)
        if not path.exists():
            assert not required, f"{page} does not exist"
            print(f"note: there is no {page} yet, so nothing is filled in there")
            continue
        text, filled = fill(path.read_text(encoding="utf-8"), parts)
        lacking = [name for name in required if name not in filled]
        assert not lacking, (f"{page} has no marker lines for: {', '.join(lacking)}. Add the two lines "
                             f"{MARK.format(name=lacking[0], edge='start')} and {MARK.format(name=lacking[0], edge='end')} "
                             "where that part should appear")
        text, written = fill_figures(text, texts, page)
        pages[page] = (text, filled, written)

    print(f"note: {facts['days']} test days, from {facts['first_day'].date()} to {facts['last_day'].date()}, "
          f"with {facts['skipped_days']} skipped in between")
    if facts["live_days"]:
        print(f"note: the live record in {LIVE}/ has {facts['live_days']} days")
    else:
        print(f"note: no live record in {LIVE}/ yet, so the write-up says that it has not started")
    for sentence in said:
        print(f"- {sentence}")
    Path("reports").mkdir(exist_ok=True)
    draw_chart(profits, CHART)
    Path(FACTS).write_text(facts_page(texts, said, parts["factors"]), encoding="utf-8")
    Path(CV).write_text(cv_line(facts) + "\n", encoding="utf-8")
    for page, (text, filled, written) in pages.items():
        for line, name, old, new in written:
            if old not in ("", "?", new):                           # a first fill replaces a stand-in: nothing to reread
                print(f"note: {page}, line {line}: {name} was '{old}' and is now '{new}'. Reread that sentence")
        Path(page).write_text(text, encoding="utf-8")
        print(f"saved {page} with parts: {', '.join(filled) if filled else 'none'}. Figures filled: {len(written)}")
    print(f"saved {CHART}, {FACTS} and {CV}")


if __name__ == "__main__":
    main()