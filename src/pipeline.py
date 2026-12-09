"""The whole project in one command: run every stage in order, from fresh prices to the write-up, the dashboard's files and their check sheet.

Run with:  python -m src.pipeline
"""
import importlib
import time
from pathlib import Path

STAGES = (                                    # each stage and the module whose main() does it, in the order the data flows
    ("prices", "src.ingest.prices"),
    ("weather and load", "src.ingest.weather_and_load"),
    ("features", "src.features.build_features"),
    ("baselines", "src.backtest.replay"),
    ("model", "src.models.gbm"),
    ("battery", "src.dispatch.battery"),
    ("what-if", "src.doe.whatif"),
    ("write-up", "src.report.writeup"),
    ("market", "src.ingest.market"),          # from here on, the dashboard: each stage reads what the stages above it have saved
    ("plans", "src.dispatch.plans"),
    ("builder", "src.doe.builder"),
    ("knock-out", "src.models.knockout"),
    ("export", "src.report.tableau"),
    ("checks", "src.report.checks"),
)
SETTINGS = "config/model.json"                # Step 6's lock: without it the model stage would choose settings, not forecast


def run(stages=STAGES, load=importlib.import_module):
    """Call main() of each stage in turn and return the seconds each took. A stage that fails stops the ones after it."""
    took = {}
    for number, (name, module) in enumerate(stages, start=1):
        print(f"=== stage {number} of {len(stages)}: {name} ({module}) ===", flush=True)
        started = time.perf_counter()
        load(module).main()
        took[name] = time.perf_counter() - started
    return took


def main():
    assert Path(SETTINGS).exists(), (f"{SETTINGS} is missing, so the model is not frozen. "
                                     "Run python -m src.models.gbm by hand first, as in Step 6")
    took = run()
    print("=== done: " + ", ".join(f"{name} {seconds:.0f} s" for name, seconds in took.items()) + " ===")


if __name__ == "__main__":
    main()