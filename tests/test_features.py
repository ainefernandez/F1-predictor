import numpy as np
import pandas as pd
import pytest

import features


def test_deleted_lap_is_removed():
    laps = pd.DataFrame({
        "driver_number": [4, 4, 1, 1], "lap_number": [12, 13, 12, 8 + features.LAP_SHIFT],
        "lap_duration": [83.456, 84.0, 83.456, 95.0],
    })
    messages = pd.Series([
        "CAR 4 (NOR) TIME 1:23.456 DELETED - TRACK LIMITS AT TURN 4 LAP 12 15:32:10",
        "CAR 1 (VER) LAP DELETED - TRACK LIMITS AT TURN 1 LAP 8 16:12:34 (PIT)",
        "CAR 1 (VER) LAP DELETED - TRACK LIMITS AT TURN 19 (NEXT LAP PIT)",
        "GREEN LIGHT - PIT EXIT OPEN",
    ])
    out = features.drop_deleted(laps, messages)
    assert out["driver_number"].tolist() == [4, 1]
    assert out["lap_duration"].tolist() == [84.0, 83.456]
    # a session with no laps, like Las Vegas 2026 FP1, must not crash
    assert features.drop_deleted(laps.iloc[:0], messages).columns.tolist() == list(laps)


def test_practice_gaps():
    laps = pd.DataFrame({
        "driver_number": [1, 1, 2],
        "lap_duration": [100.0, 101.0, 102.0],
        "duration_sector_1": [30.0, 29.0, 31.0],
        "duration_sector_2": [30.0, 31.0, 31.0],
        "duration_sector_3": [40.0, 41.0, 40.0],
        "compound": ["MEDIUM", "SOFT", "SOFT"],
    })
    out = features.practice_features(laps).set_index("driver_number")
    assert out.loc[2, "best_gap"] == pytest.approx(2.0)
    assert out.loc[2, "soft_gap"] == pytest.approx(100 * (102 / 101 - 1))
    assert out.loc[2, "ideal_gap"] == pytest.approx(100 * (102 / 99 - 1))
    assert out.loc[1, "practice_laps"] == 2


def practice_rows(wet_fp1, wet_fp2):
    return pd.DataFrame({
        "meeting_key": 1, "driver_number": 1,
        "session_name": ["Practice 1", "Practice 2"],
        "best_gap": [0.5, 0.9], "soft_gap": [0.5, 0.9], "ideal_gap": [0.5, 0.9],
        "practice_laps": [5, 7], "practice_wet": [wet_fp1, wet_fp2],
    })


def test_wet_practice_is_ignored_when_there_is_a_dry_one():
    out = features.combine_practice(practice_rows(1.0, 0.0)).iloc[0]
    assert (out["best_gap"], out["practice_laps"], out["practice_wet"]) == (0.9, 7, 0)
    assert out["has_fp2"] == 1
    out = features.combine_practice(practice_rows(1.0, 1.0)).iloc[0]
    assert (out["best_gap"], out["practice_laps"], out["practice_wet"]) == (0.5, 12, 1)


@pytest.fixture
def history():
    index = pd.DataFrame({
        "session_key": [1, 2, 3], "meeting_key": [1, 2, 3],
        "date_start": ["2024-12-01", "2025-03-01", "2025-03-08"],
    })
    gaps = {1: [0.0, 1.0, 2.0, 2.0], 2: [0.2, 0.0, 1.0, 3.0], 3: [0.0, 0.1, 0.2, 0.3]}
    target = pd.concat([pd.DataFrame({
        "session_key": k, "meeting_key": k, "year": 2024 if k == 1 else 2025,
        "driver_number": [1, 2, 3, 4], "name_acronym": ["A", "B", "C", "D"],
        "team_name": ["X", "X", "RB" if k == 1 else "Racing Bulls",
                      "RB" if k == 1 else "Racing Bulls"],
        "pace_gap_pct": g, "position": [1, 2, 3, 4],
    }) for k, g in gaps.items()], ignore_index=True)
    return target, index


def test_history_values(history):
    out = features.history_features(*history).set_index(["session_key", "name_acronym"])
    assert out.loc[1, ["driver_form", "team_form", "mate_gap"]].isna().all().all()
    assert out.loc[(3, "A"), "driver_form"] == pytest.approx(0.1)  # mean of 0.0, 0.2
    assert out.loc[(3, "A"), "mate_gap"] == pytest.approx(-0.4)  # mean of -1.0, 0.2
    assert out.loc[(3, "C"), "team_form"] == pytest.approx(1.5)  # RB and Racing Bulls
    assert out.loc[(3, "A"), "season_sessions"] == 1


def test_results_never_leak_into_their_own_weekend(history):
    target, index = history
    cols = ["driver_form", "team_form", "mate_gap", "season_sessions",
            "driver_places", "team_places"]
    before = features.history_features(target, index).set_index("session_key")[cols]
    changed = target.copy()
    changed.loc[changed["session_key"] == 2, "pace_gap_pct"] = [3.0, 1.0, 0.0, 0.5]
    changed.loc[changed["session_key"] == 2, "position"] = [4, 3, 1, 2]
    after = features.history_features(changed, index).set_index("session_key")[cols]
    assert np.allclose(before.loc[[1, 2]], after.loc[[1, 2]], equal_nan=True)
    for col in set(cols) - {"season_sessions"}:
        assert not np.allclose(before.loc[3, col], after.loc[3, col])


def test_newer_results_count_more():
    assert features.recent(pd.Series([1.0, 1.0, 0.0])) < 2 / 3
    assert features.recent(pd.Series([0.0, 1.0, 1.0])) > 2 / 3
