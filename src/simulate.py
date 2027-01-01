"""Turn predicted pace into chances of pole, top 3 and Q3.

python src/simulate.py                  replay 2024 and 2025
python src/simulate.py 2026 --final     the final exam, run it once at the end

Every qualifying is run thousands of times. Each run adds a real past mistake
of the model to every driver, so surprises happen as often as they really do.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "predictions"

RUNS = 10_000
NEIGHBOURS = 120  # past teams of similar pace to borrow mistakes from
CHANCES = {"pole": 1, "top3": 3, "q3": 10}


def past_mistakes(train):
    """Mistakes on weekends the model had not seen, kept in teammate pairs.

    Keeping pairs together matters: if we misjudge a car, both drivers are wrong.
    """
    train = train.reset_index(drop=True)
    pred = pd.Series(np.nan, index=train.index)
    for fit, test in GroupKFold(10).split(train, groups=train["meeting_key"]):
        m = model.linear().fit(train.loc[fit, model.FEATURES], train.loc[fit, "pace"])
        pred[test] = m.predict(train.loc[test, model.FEATURES])
    df = train.assign(pred=pred, mistake=train["pace"] - pred)

    pairs = []
    for _, team in df.groupby(["session_key", "team"]):
        if len(team) == 2:
            quick, slow = team.sort_values("pred")["mistake"]
            pairs.append((team["pred"].mean(), quick, slow))
    return np.array(pairs)


def simulate(session, pairs, rng):
    """Chances for one qualifying, from RUNS simulated ones."""
    pred = session["pred"].to_numpy()
    pace = np.empty((RUNS, len(session)))
    for cars in session.reset_index(drop=True).groupby("team").groups.values():
        cars = sorted(cars, key=lambda i: pred[i])
        distance = np.abs(pairs[:, 0] - pred[cars].mean())
        similar = pairs[np.argsort(distance)[:NEIGHBOURS]]
        drawn = similar[rng.integers(len(similar), size=RUNS)]
        for n, car in enumerate(cars):
            pace[:, car] = pred[car] + drawn[:, 1 + min(n, 1)]
    place = pace.argsort(axis=1).argsort(axis=1) + 1
    return session.assign(**{f"p_{name}": (place <= top).mean(axis=0)
                             for name, top in CHANCES.items()})


def replay(df, year):
    df = model.add_target(df)
    train = df[df["year"] < year].dropna(subset=["pace"])
    season = df[df["year"] == year].copy()
    fitted = model.linear().fit(train[model.FEATURES], train["pace"])
    season["pred"] = fitted.predict(season[model.FEATURES])
    pairs, rng = past_mistakes(train), np.random.default_rng(year)
    return pd.concat([simulate(g, pairs, rng)
                      for _, g in season.groupby("session_key", sort=False)])


def honesty(df, name, edges):
    """When we said X%, how often did it happen?"""
    happened = df["position"] <= CHANCES[name]
    groups = pd.cut(df[f"p_{name}"], edges, include_lowest=True)
    table = pd.DataFrame({"said_%": 100 * df[f"p_{name}"], "happened_%": 100 * happened})
    out = table.groupby(groups, observed=True).mean().round(0).astype(int)
    out["times"] = table.groupby(groups, observed=True).size()
    return out.reset_index(drop=True).to_string(index=False)


def card(g):
    """Text for one post."""
    r = g.iloc[0]

    def line(rows, col):
        return " | ".join(f"{d} {p:.0%}" for d, p in zip(rows["name_acronym"], rows[col]))

    fight = g[g["p_q3"].between(0.3, 0.75)].sort_values("p_q3", ascending=False)
    return "\n".join([
        f"{r['location']} {r['year']}, {r['session_name']}",
        "Top 5:       " + ", ".join(g.nsmallest(5, "pred")["name_acronym"]),
        "Pole:        " + line(g.nlargest(4, "p_pole"), "p_pole"),
        "Q3 fight:    " + line(fight, "p_q3"),
        "Real top 5:  " + ", ".join(g.nsmallest(5, "position")["name_acronym"]),
    ])


def main(args):
    years = [int(a) for a in args if a.isdigit()] or [model.EXAM_YEAR - 2, model.EXAM_YEAR - 1]
    if model.EXAM_YEAR in years and "--final" not in args:
        sys.exit(f"{model.EXAM_YEAR} is the final exam. Add --final when it is finished.")

    df = pd.read_csv(DATA / "features.csv")
    seasons = [replay(df, y) for y in years]
    OUT.mkdir(exist_ok=True)
    for year, season in zip(years, seasons):
        poles = season.groupby("name_acronym").agg(
            expected=("p_pole", "sum"), real=("position", lambda p: (p == 1).sum()))
        print(f"\n{year} poles, expected and real ({season['session_key'].nunique()} sessions)")
        print(poles[poles.max(axis=1) >= 1].round(1)
              .sort_values("real", ascending=False).to_string())
        cols = ["year", "round", "location", "session_name", "name_acronym", "team",
                "position", "pred", "p_pole", "p_top3", "p_q3"]
        season[cols].round(3).to_csv(OUT / f"chances_{year}.csv", index=False)

    every = pd.concat(seasons)
    print("\nAre the Q3 chances honest?")
    print(honesty(every, "q3", [0, .1, .25, .4, .6, .75, .9, 1]))
    print("\nAre the pole chances honest?")
    print(honesty(every, "pole", [0, .02, .1, .2, .3, 1]))
    last = every[every["session_key"] == every["session_key"].iloc[-1]]
    print("\nExample post\n" + card(last))


if __name__ == "__main__":
    main(sys.argv[1:])
