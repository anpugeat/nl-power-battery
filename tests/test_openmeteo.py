import pandas as pd
import requests

from src.ingest.entsoe_inputs import pull_load, read_load
from src.ingest.openmeteo import LEAD, check_hourly, chunks, combine, to_frame


def make_payload(start, end):
    """Stand-in for one Open-Meteo answer."""
    hours = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    hourly = {"time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours]}
    for name in ("wind_speed_100m", "shortwave_radiation", "temperature_2m"):
        hourly[name + LEAD] = [1.0] * len(hours)
    return {"hourly": hourly}


def test_weather_answer_becomes_an_hourly_utc_table():
    frame = to_frame(make_payload("2024-06-01", "2024-06-07"))
    assert len(frame) == 7 * 24
    assert str(frame.index.tz) == "UTC"
    assert list(frame.columns) == ["wind_speed_100m", "shortwave_radiation", "temperature_2m"]


def test_chunks_cover_every_day_once():
    days = pd.DatetimeIndex([])
    for start, end in chunks("2024-01-01", "2026-11-21"):
        days = days.append(pd.date_range(start, end, freq="D"))
    assert days.equals(pd.date_range("2024-01-01", "2026-11-21", freq="D"))


def test_combine_joins_the_files_and_the_check_finds_gaps(tmp_path):
    points = pd.DataFrame({"name": ["a", "b"], "lat": [52.0, 53.0], "lon": [4.0, 5.0]})
    for name in points["name"]:
        for start, end in chunks("2024-01-01", "2024-06-30"):
            to_frame(make_payload(start, end)).to_csv(tmp_path / f"{name}_{start}_{end}.csv")
    weather = combine(points, folder=tmp_path)
    assert weather.shape[1] == 6
    missing, blanks = check_hourly(weather, "2024-01-01", "2024-06-30")
    assert len(missing) == 0 and len(blanks) == 0
    missing, _ = check_hourly(weather.drop(weather.index[100:103]), "2024-01-01", "2024-06-30")
    assert len(missing) == 3


class FlakyClient:
    """Stand-in for ENTSO-E that fails once for March, as the real service sometimes does."""

    def __init__(self):
        self.failed = False

    def query_load_forecast(self, zone, start, end):
        if start.month == 3 and not self.failed:
            self.failed = True
            raise requests.ConnectionError("dropped")
        index = pd.date_range(start, end, freq="15min")
        return pd.DataFrame({"Forecasted Load": 10000.0}, index=index)


def test_load_pull_resumes_after_a_failure(tmp_path):
    client = FlakyClient()
    pull_load(client, "NL", "2024-01-01", "2024-06-01", folder=tmp_path, pause=0)
    assert len(list(tmp_path.glob("NL_*.csv"))) == 5  # March failed
    pull_load(client, "NL", "2024-01-01", "2024-06-01", folder=tmp_path, pause=0)
    assert len(list(tmp_path.glob("NL_*.csv"))) == 6  # the second run filled it
    load = read_load("NL", folder=tmp_path)
    assert load.isna().sum() == 0
    assert str(load.index.tz) == "UTC"


class DatedClient:
    """Stand-in for ENTSO-E on one day: it knows the forecasts up to the end of the day after, as the real service does, and counts what it is asked. It can be made to fail."""

    def __init__(self, today, fails=False):
        self.until, self.fails, self.asked = pd.Timestamp(today, tz="Europe/Amsterdam") + pd.Timedelta(days=2), fails, []

    def query_load_forecast(self, zone, start, end):
        self.asked.append(f"{start:%Y-%m}")
        if self.fails:
            raise requests.ConnectionError("dropped")
        index = pd.date_range(start, min(end, self.until), freq="15min", inclusive="left")
        return pd.DataFrame({"Forecasted Load": 10000.0}, index=index)


def last_hour(folder):
    """The last hour of the saved NL forecasts, on the Amsterdam clock."""
    return str(read_load("NL", folder=folder).index[-1].tz_convert("Europe/Amsterdam"))


def test_a_month_saved_before_it_was_over_is_fetched_again_and_a_whole_month_is_not(tmp_path, capsys):
    pull_load(DatedClient("2024-06-22"), "NL", "2024-05-01", "2024-06-01", folder=tmp_path, pause=0)      # a run on 22 June: the forecasts end with the 23rd
    assert last_hour(tmp_path) == "2024-06-23 23:00:00+02:00"
    later = DatedClient("2024-07-09")
    pull_load(later, "NL", "2024-05-01", "2024-06-01", folder=tmp_path, pause=0)                          # a run in July, when June is over
    assert later.asked == ["2024-06"]                                                                      # June stops short and is fetched again. May is whole and is left alone
    assert "note: NL 2024-06 stops before the month's end. It is fetched again" in capsys.readouterr().out
    assert last_hour(tmp_path) == "2024-06-30 23:00:00+02:00" and read_load("NL", folder=tmp_path).isna().sum() == 0
    again = DatedClient("2024-07-10")
    pull_load(again, "NL", "2024-05-01", "2024-06-01", folder=tmp_path, pause=0)
    assert again.asked == [] and capsys.readouterr().out == ""                                             # a month that is saved whole is never fetched twice


def test_a_second_fetch_that_fails_keeps_what_was_saved(tmp_path):
    pull_load(DatedClient("2024-06-22"), "NL", "2024-06-01", "2024-06-01", folder=tmp_path, pause=0)
    down = DatedClient("2024-07-09", fails=True)
    pull_load(down, "NL", "2024-06-01", "2024-06-01", folder=tmp_path, pause=0)
    assert down.asked == ["2024-06"] and last_hour(tmp_path) == "2024-06-23 23:00:00+02:00"               # asked, failed, and the 23 days are still there