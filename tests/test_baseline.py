import pandas as pd
import pytest

import baseline
from score import score_sessions


def test_perfect_and_reversed_order():
    df = pd.DataFrame({
        "session_key": 1, "year": 2025, "is_sprint": False,
        "position": range(1, 21), "good": range(1, 21), "bad": range(20, 0, -1),
    })
    good = score_sessions(df, "good").iloc[0]
    assert (good["order"], good["pole"], good["top3"], good["q3"]) == (1, 1, 3, 10)
    bad = score_sessions(df, "bad").iloc[0]
    assert (bad["order"], bad["pole"], bad["top3"], bad["q3"]) == (-1, 0, 0, 0)


def test_practice_gap():
    laps = pd.DataFrame({"driver_number": [1, 1, 2], "lap_duration": [101.0, 100.0, 102.0]})
    assert baseline.practice_gap(laps).tolist() == pytest.approx([0, 2])


def test_form_never_sees_this_weekend_or_the_future():
    # weekend 1: one session. weekend 2: sprint qualifying, then qualifying
    index = pd.DataFrame({
        "session_key": [1, 2, 3, 4],
        "meeting_key": [10, 20, 20, 30],
        "date_start": ["2025-03-01", "2025-03-08", "2025-03-09", "2025-03-16"],
    })
    target = pd.DataFrame({
        "session_key": [1, 2, 3, 4], "meeting_key": [10, 20, 20, 30],
        "driver_number": [4, 4, 4, 1], "name_acronym": "AAA", "position": [5, 1, 3, 20],
    })
    out = baseline.add_form(target, index).set_index("session_key")
    assert pd.isna(out.loc[1, "form"])
    assert out.loc[2, "form"] == 5
    assert out.loc[3, "form"] == 5  # not 1, which happened the same weekend
    assert out.loc[4, "form"] == 3  # mean of 5, 1, 3
    assert out.loc[4, "last_quali"] == 3
