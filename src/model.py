"""Predict qualifying race by race, as if every weekend were live.

python src/model.py                  replay 2024 and 2025
python src/model.py 2026 --final     the final exam, run it once at the end

Each season is predicted by a model trained only on earlier seasons. It is not
retrained during the season, but every result updates form for the next race.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import baseline
from score import score_sessions

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "predictions"

FEATURES = ["best_rank", "ideal_rank", "team_rank", "driver_places", "team_places",
            "circuit_fit"]
TRUST = ["practice_laps", "practice_wet", "has_fp2", "season_sessions"]
MAX_GAP = 5.0
EXAM_YEAR = 2026


def linear():
    """Huber: a straight-line model that is not thrown off by crashes."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), HuberRegressor())


def lightgbm():
    return LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=7,
                         min_child_samples=30, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, reg_lambda=5, random_state=0, verbose=-1)


MODELS = {"linear": (linear, FEATURES), "lightgbm": (lightgbm, FEATURES + TRUST)}


def add_target(df):
    """Pace compared with the middle of the field, in %. Negative is quicker."""
    gap = df["pace_gap_pct"].clip(upper=MAX_GAP)
    return df.assign(pace=gap - gap.groupby(df["session_key"]).transform("median"))


def add_baseline(df, index):
    """Half practice order, half average position in the last 5 qualifyings."""
    form = baseline.add_form(df.drop(columns="date"), index)
    form = form[["session_key", "name_acronym", "form"]]
    out = df.merge(form, on=["session_key", "name_acronym"], how="left")
    ranks = out.groupby("session_key")[["best_gap", "form"]].rank(na_option="bottom")
    return out.assign(baseline=ranks.mean(axis=1))


def replay(df, year):
    df = add_target(df)
    train = df[df["year"] < year].dropna(subset=["pace"])
    season = df[df["year"] == year].copy()
    for name, (make, cols) in MODELS.items():
        model = make().fit(train[cols], train["pace"])
        season[name] = model.predict(season[cols])
    return season


def top3(g, by):
    return " ".join(g.nsmallest(3, by)["name_acronym"])


def races(season, name):
    """One line per qualifying."""
    scores = score_sessions(season, name).set_index("session_key")
    base = score_sessions(season, "baseline").set_index("session_key")
    rows = []
    for key, g in season.groupby("session_key", sort=False):
        r, s = g.iloc[0], scores.loc[key]
        rows.append({"round": r["round"], "race": r["location"],
                     "type": "sprint" if "Sprint" in r["session_name"] else "quali",
                     "predicted": top3(g, name), "real": top3(g, "position"),
                     "q3": f"{s['q3']}/10", "order": round(s["order"], 2),
                     "vs_base": round(s["order"] - base.loc[key, "order"], 2)})
    return pd.DataFrame(rows)


def summary(season):
    base = score_sessions(season, "baseline")
    rows = []
    for name in ["baseline", *MODELS]:
        s = score_sessions(season, name)
        diff = s["order"] - base["order"]
        rows.append({"method": name, **s[["order", "pole", "top3", "q3"]].mean().round(3),
                     "vs_base": round(diff.mean(), 3),
                     "+/-": round(diff.std() / np.sqrt(len(diff)), 3),
                     "better_in": f"{(diff > 0).sum()}/{len(diff)}"})
    return pd.DataFrame(rows).to_string(index=False)


def hits(season):
    """How many qualifyings were called completely right."""
    rows = []
    for name in ["baseline", *MODELS]:
        s = score_sessions(season, name)
        row = {"method": name}
        for col in ["pole", "top3_any", "top3_exact", "top10_any", "top10_exact"]:
            row[col] = f"{int(s[col].sum())}/{len(s)}"
        row["exact_places_in_top10"] = round(s["places"].mean(), 2)
        rows.append(row)
    return pd.DataFrame(rows).to_string(index=False)


def main(args):
    years = [int(a) for a in args if a.isdigit()] or [EXAM_YEAR - 2, EXAM_YEAR - 1]
    if EXAM_YEAR in years and "--final" not in args:
        sys.exit(f"{EXAM_YEAR} is the final exam. Add --final when the model is finished.")

    index = pd.read_csv(DATA / "sessions.csv")
    df = add_baseline(pd.read_csv(DATA / "features.csv"), index)
    seasons = [replay(df, y) for y in years]
    for year, season in zip(years, seasons):
        print(f"\n{year}, trained on {df['year'].min()}-{year - 1}")
        print(summary(season))
        OUT.mkdir(exist_ok=True)
        cols = ["year", "round", "location", "session_name", "name_acronym", "team",
                "position", "pace", "baseline", *MODELS]
        season[cols].round(3).to_csv(OUT / f"replay_{year}.csv", index=False)
    if len(seasons) > 1:
        print("\nAll together")
        print(summary(pd.concat(seasons)))
    print("\nCompletely right (any = right drivers, exact = right order too)")
    print(hits(pd.concat(seasons)))
    print(f"\n{years[-1]} race by race, linear model")
    print(races(seasons[-1], "linear").to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
