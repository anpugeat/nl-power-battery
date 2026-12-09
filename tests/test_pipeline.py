import importlib.util

import pytest

import src.pipeline as pipe


class Stage:
    """A stand-in for a stage's module: its main() signs a logbook, and fails when told to."""

    def __init__(self, name, log, fails=False):
        self.name, self.log, self.fails = name, log, fails

    def main(self):
        self.log.append(self.name)
        if self.fails:
            raise RuntimeError(f"{self.name} went wrong")


def make_stages(log, failing=None):
    """Three stand-in stages and the function that finds each one by its module name."""
    names = ("first", "second", "third")
    modules = {f"stand_in.{name}": Stage(name, log, fails=(name == failing)) for name in names}
    return tuple((name, f"stand_in.{name}") for name in names), modules.__getitem__


def test_the_stages_run_once_each_in_the_order_given():
    log = []
    stages, load = make_stages(log)
    took = pipe.run(stages, load)
    assert log == ["first", "second", "third"]
    assert list(took) == ["first", "second", "third"] and all(seconds >= 0 for seconds in took.values())


def test_a_stage_that_fails_stops_the_ones_after_it(capsys):
    log = []
    stages, load = make_stages(log, failing="second")
    with pytest.raises(RuntimeError, match="second went wrong"):
        pipe.run(stages, load)
    assert log == ["first", "second"]
    assert capsys.readouterr().out.splitlines()[-1] == "=== stage 2 of 3: second (stand_in.second) ==="    # the last heading names it


def test_the_real_stages_follow_the_data_and_every_one_can_be_found():
    assert [name for name, module in pipe.STAGES] == ["prices", "weather and load", "features", "baselines", "model",
                                                     "battery", "what-if", "write-up", "market", "plans", "builder",
                                                     "knock-out", "export", "checks"]
    for name, module in pipe.STAGES:
        assert importlib.util.find_spec(module) is not None, f"the {name} stage names a module that does not exist: {module}"
    assert len({module for name, module in pipe.STAGES}) == len(pipe.STAGES)      # no command runs twice


def test_every_dashboard_stage_runs_after_the_stages_it_reads_from():
    reads = {"market": ["prices"],                                 # the daily prices the Market tab draws beside the older ones
             "plans": ["battery"],                                 # the hourly plans, and the profits they must add up to
             "builder": ["what-if"],                               # the runs the two share, which must agree
             "knock-out": ["model"],                               # the frozen model and the error Step 6 saved for it
             "export": ["baselines", "model", "battery", "what-if", "market", "plans", "builder", "knock-out"],
             "checks": ["write-up", "export"]}                     # the README's figures, and the files Tableau reads
    place = {name: number for number, (name, module) in enumerate(pipe.STAGES)}
    for stage, earlier in reads.items():
        for name in earlier:
            assert place[name] < place[stage], f"the {stage} stage runs before the {name} stage, which it reads from"
    assert pipe.STAGES[-1] == ("checks", "src.report.checks")      # nothing is written after the check sheet


def test_the_morning_job_and_its_sheet_are_not_stages():
    modules = [module for name, module in pipe.STAGES]
    assert not [module for module in modules if module.startswith("src.live")]    # they belong to the daily job on GitHub


def test_nothing_runs_until_the_model_is_frozen(tmp_path, monkeypatch):
    ran = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipe, "run", lambda: ran.append("everything") or {})
    with pytest.raises(AssertionError, match="not frozen"):
        pipe.main()
    assert ran == []

    (tmp_path / "config").mkdir()
    (tmp_path / "config/model.json").write_text("{}")
    pipe.main()
    assert ran == ["everything"]