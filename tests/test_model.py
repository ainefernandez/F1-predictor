import numpy as np
import pandas as pd
import pytest

import model


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    rows = []
    for key in range(30):
        speed = np.arange(20) / 19
        rows.append(pd.DataFrame({
            "session_key": key, "year": 2024 if key < 20 else 2025,
            "pace_gap_pct": 2 * speed + rng.normal(0, 0.1, 20).clip(-0.2, 0.2) + 0.2,
            **{c: speed + rng.normal(0, 0.05, 20) for c in model.FEATURES},
            **{c: 1.0 for c in model.TRUST},
        }))
    return pd.concat(rows, ignore_index=True)


def test_replay_finds_the_quick_drivers(data):
    season = model.replay(data, 2025)
    assert season["year"].unique().tolist() == [2025]
    for name in model.MODELS:
        assert season[name].corr(season["pace"]) > 0.9


def test_season_being_predicted_is_never_trained_on(data):
    before = model.replay(data, 2025)
    changed = data.copy()
    now = changed["year"] == 2025
    changed.loc[now, "pace_gap_pct"] = 2.5 - changed.loc[now, "pace_gap_pct"]
    after = model.replay(changed, 2025)
    for name in model.MODELS:
        assert np.allclose(before[name], after[name])


def test_exam_year_is_protected():
    with pytest.raises(SystemExit):
        model.main(["2026"])
