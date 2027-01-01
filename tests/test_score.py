import pandas as pd

from score import score_sessions


def score(predicted):
    df = pd.DataFrame({"session_key": 1, "year": 2025, "is_sprint": False,
                       "position": range(1, 21), "pred": predicted})
    return score_sessions(df, "pred").iloc[0]


def test_everything_right():
    s = score(list(range(1, 21)))
    assert s[["top3_any", "top3_exact", "top10_any", "top10_exact"]].all()
    assert s["places"] == 10


def test_right_drivers_in_the_wrong_order():
    s = score([2, 1, 3, *range(4, 21)])
    assert s["top3_any"] and not s["top3_exact"]
    assert s["top10_any"] and not s["top10_exact"]
    assert s["places"] == 8


def test_one_wrong_driver():
    s = score([1, 2, 4, 3, *range(5, 21)])
    assert not s["top3_any"] and not s["top3_exact"]
    assert s["top3"] == 2 and s["top10_any"]
