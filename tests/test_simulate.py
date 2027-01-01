import numpy as np
import pandas as pd
import pytest

import simulate


@pytest.fixture
def chances():
    rng = np.random.default_rng(0)
    session = pd.DataFrame({
        "team": [f"T{i // 2}" for i in range(20)],
        "pred": np.linspace(-1, 1, 20), "session_key": 1,
    })
    pairs = np.column_stack([rng.uniform(-1, 1, 500), rng.normal(0, 0.3, (500, 2))])
    return simulate.simulate(session, pairs, rng)


def test_chances_add_up(chances):
    assert chances["p_pole"].sum() == pytest.approx(1)
    assert chances["p_top3"].sum() == pytest.approx(3)
    assert chances["p_q3"].sum() == pytest.approx(10)


def test_quicker_drivers_get_better_chances(chances):
    assert chances["p_pole"].idxmax() in (0, 1)
    assert chances["p_q3"].iloc[0] > 0.95
    assert chances["p_q3"].iloc[-1] < 0.05
    assert (chances["p_pole"] <= chances["p_top3"]).all()


def test_exam_year_is_protected():
    with pytest.raises(SystemExit):
        simulate.main(["2026"])
