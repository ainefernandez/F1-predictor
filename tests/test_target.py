import pandas as pd
import pytest

import target


def results(rows):
    return pd.DataFrame(rows, columns=["driver_number", "position", "q1", "q2", "q3"])


def test_track_gain_is_removed():
    # the track gets 1% quicker each part, and every driver is equally good
    out = target.add_pace(results([
        (1, 1, 100.0, 99.0, 98.01),
        (2, 2, 100.0, 99.0, 98.01),
        (3, 3, 100.0, 99.0, None),
        (4, 4, 100.0, None, None),
    ]))
    assert out["pace_gap_pct"].tolist() == pytest.approx([0, 0, 0, 0], abs=1e-9)


def test_gap_size_is_right():
    out = target.add_pace(results([
        (1, 1, 100.0, 99.0, 98.0),
        (2, 2, 101.0, 99.99, 98.98),
    ]))
    assert out["pace_gap_pct"].tolist() == pytest.approx([0, 1.0], abs=1e-6)


def test_crash_in_q3_uses_q2_time():
    out = target.add_pace(results([
        (1, 1, 100.0, 99.0, 98.0),
        (2, 2, 100.0, 99.0, 98.0),
        (3, 10, 100.0, 99.0, None),
    ]))
    assert out["pace_gap_pct"].iloc[2] == pytest.approx(0, abs=1e-9)
    assert out["reached_q3"].iloc[2]


def test_driver_without_time_is_missing():
    out = target.add_pace(results([
        (1, 1, 100.0, 99.0, 98.0),
        (2, None, None, None, None),
    ]))
    assert pd.isna(out["pace_gap_pct"].iloc[1])
    assert not out["reached_q3"].iloc[1]
