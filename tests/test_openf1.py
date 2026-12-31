import pandas as pd
import pytest

import openf1

FAKE = {
    "laps": pd.DataFrame({
        "driver_number": [1, 1, 1, 4],
        "lap_number": [1, 2, 3, 1],
        "lap_duration": [95.0, 94.0, 93.0, 96.0],
    }),
    "drivers": pd.DataFrame({
        "driver_number": [1, 4],
        "name_acronym": ["AAA", "BBB"],
        "team_name": ["Team A", "Team B"],
    }),
    # both stints claim lap 2, and driver 4 has no stint
    "stints": pd.DataFrame({
        "driver_number": [1, 1],
        "lap_start": [1, 2],
        "lap_end": [2, 3],
        "compound": ["MEDIUM", "SOFT"],
        "tyre_age_at_start": [0, 3],
    }),
}


@pytest.fixture
def laps(monkeypatch):
    monkeypatch.setattr(openf1, "get", lambda endpoint, **params: FAKE[endpoint].copy())
    return openf1.load_laps(session_key=1)


def test_no_laps_lost_or_duplicated(laps):
    assert len(laps) == 4
    assert not laps.duplicated(["driver_number", "lap_number"]).any()


def test_compound_and_tyre_life(laps):
    d1 = laps[laps["driver_number"] == 1].sort_values("lap_number")
    assert d1["compound"].tolist() == ["MEDIUM", "SOFT", "SOFT"]
    assert d1["tyre_life"].tolist() == [0, 3, 4]


def test_driver_without_stint_is_kept(laps):
    d4 = laps[laps["driver_number"] == 4]
    assert d4["team_name"].item() == "Team B"
    assert d4["compound"].isna().all()
