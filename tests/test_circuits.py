import pandas as pd
import pytest

import circuits

SHAPES = {"street": (2.0, 2.0, -1.0), "fast": (-1.0, -0.5, 1.0)}


def history(results):
    """results: (date, circuit, vs_form) for one driver."""
    return pd.DataFrame([
        {"driver": "AAA", "date": pd.Timestamp(d), "vs_form": v,
         **dict(zip(["density", "street", "courseLength"], SHAPES[c]))}
        for d, c, v in results])


def race(date, circuit):
    return pd.Series({"date": pd.Timestamp(date),
                      **dict(zip(["density", "street", "courseLength"], SHAPES[circuit]))})


PAST = [("2024-05-01", "street", -0.3), ("2024-09-01", "street", -0.3),
        ("2024-07-01", "fast", 0.2), ("2024-08-01", "fast", 0.2)]


def test_uses_circuits_like_this_one():
    df = history(PAST)
    assert circuits.circuit_fit(df, race("2025-05-01", "street"))["AAA"] < -0.1
    assert circuits.circuit_fit(df, race("2025-07-01", "fast"))["AAA"] > 0.05


def test_few_races_give_a_small_score():
    one = circuits.circuit_fit(history(PAST[:1]), race("2025-05-01", "street"))["AAA"]
    assert one == pytest.approx(-0.3 / 4)


def test_never_uses_the_race_itself_or_later():
    target = race("2025-05-01", "street")
    before = circuits.circuit_fit(history(PAST), target)["AAA"]
    later = history([*PAST, ("2025-05-01", "street", 0.9), ("2025-06-01", "street", 0.9)])
    assert circuits.circuit_fit(later, target)["AAA"] == pytest.approx(before)
