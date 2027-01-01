import pandas as pd
import pytest

import extract

NOW = pd.Timestamp("2026-06-01", tz="UTC")


def session(key, meeting, name, date, cancelled=False):
    return {"session_key": key, "meeting_key": meeting, "session_name": name,
            "date_start": f"{date}T10:00:00+00:00", "date_end": f"{date}T11:00:00+00:00",
            "year": 2026, "location": "X", "is_cancelled": cancelled, "circuit_key": 1}


SESSIONS = pd.DataFrame([
    session(1, 10, "Practice 1", "2026-02-20"),  # testing: no race
    session(2, 11, "Practice 1", "2026-03-06"),
    session(3, 11, "Practice 2", "2026-03-06"),
    session(4, 11, "Practice 3", "2026-03-07"),
    session(5, 11, "Qualifying", "2026-03-07"),
    session(6, 11, "Race", "2026-03-08"),
    session(7, 12, "Practice 1", "2026-04-03", cancelled=True),
    session(8, 12, "Race", "2026-04-05", cancelled=True),
    session(9, 13, "Practice 1", "2026-05-01"),
    session(10, 13, "Sprint Qualifying", "2026-05-01"),
    session(11, 13, "Sprint", "2026-05-02"),
    session(12, 13, "Race", "2026-05-03"),
    session(13, 14, "Practice 1", "2026-07-03"),  # not run yet
    session(14, 14, "Race", "2026-07-05"),
])


def test_index_keeps_only_finished_sessions_we_want():
    idx = extract.build_index(SESSIONS, NOW)
    assert idx["session_key"].tolist() == [2, 3, 5, 9, 10]


def test_rounds_skip_testing_and_cancelled_races():
    idx = extract.build_index(SESSIONS, NOW).set_index("session_key")
    assert idx.loc[2, "round"] == 1
    assert idx.loc[9, "round"] == 2
    assert not idx.loc[2, "is_sprint"]
    assert idx.loc[9, "is_sprint"]


def test_quali_times_are_split():
    result = pd.DataFrame({
        "driver_number": [1, 2, 3],
        "duration": [[90.1, 89.5, 88.9], [91.0, None, None], None],
        "gap_to_leader": [[0, 0, 0], [0.9, None, None], None],
    })
    out = extract.split_quali_times(result)
    assert out["q3"].tolist()[0] == 88.9
    assert out["q1"].tolist()[:2] == [90.1, 91.0]
    assert out.loc[1:, "q2"].isna().all()
    assert "duration" not in out


def test_failed_session_is_retried_and_finished_one_skipped(tmp_path, monkeypatch):
    calls = []
    broken = {3}

    def fake_laps(key):
        calls.append(key)
        if key in broken:
            raise ValueError("no laps")
        return pd.DataFrame({"driver_number": [1], "lap_duration": [90.0]})

    def fake_get(endpoint, **params):
        if endpoint == "sessions":
            return SESSIONS.copy()
        if endpoint == "session_result":
            return pd.DataFrame({"driver_number": [1], "duration": [[90.0, 89.0, 88.0]]})
        return pd.DataFrame()

    monkeypatch.setattr(extract, "RAW", tmp_path / "raw")
    monkeypatch.setattr(extract, "INDEX", tmp_path / "sessions.csv")
    monkeypatch.setattr(extract, "load_laps", fake_laps)
    monkeypatch.setattr(extract, "get", fake_get)

    extract.main([2026])
    assert 3 in calls

    calls.clear()
    broken.clear()
    extract.main([2026])
    assert calls == [3]
    assert (tmp_path / "raw" / "laps" / "3.parquet").exists()


def test_quali_without_laps_keeps_official_result(tmp_path, monkeypatch):
    def no_laps(key):
        raise ValueError("no laps")

    def fake_get(endpoint, **params):
        if endpoint == "session_result":
            return pd.DataFrame({"driver_number": [1], "duration": [[90.0, 89.0, 88.0]]})
        return pd.DataFrame()

    monkeypatch.setattr(extract, "RAW", tmp_path)
    monkeypatch.setattr(extract, "load_laps", no_laps)
    monkeypatch.setattr(extract, "get", fake_get)

    extract.download(5, "Qualifying")
    assert extract.done_path(5, "Qualifying").exists()
    with pytest.raises(ValueError):
        extract.download(2, "Practice 1")


def test_text_position_can_be_saved(tmp_path):
    result = pd.DataFrame({
        "driver_number": [1, 2],
        "position": [1, "RT"],
        "duration": [[90.0, 89.0, 88.0], [91.0, None, None]],
    })
    out = extract.split_quali_times(result)
    out.to_parquet(tmp_path / "result.parquet")
    assert out["position"].iloc[0] == 1
    assert pd.isna(out["position"].iloc[1])
