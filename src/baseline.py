"""Simple predictions the model has to beat.

python src/baseline.py
"""
from pathlib import Path

import pandas as pd

from score import score_sessions

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data" / "processed"
METHODS = ["practice", "last_quali", "form", "practice_and_form"]
N_FORM = 5


def practice_gap(laps):
    """Each driver's best lap, as a % gap to the quickest."""
    best = laps.groupby("driver_number")["lap_duration"].min()
    return 100 * (best / best.min() - 1)


def add_practice(target, index):
    """Best gap over FP1 and FP2."""
    gaps = []
    for s in index[index["session_name"].str.contains("Practice")].itertuples():
        laps = pd.read_parquet(RAW / "laps" / f"{s.session_key}.parquet",
                               columns=["driver_number", "lap_duration"])
        g = practice_gap(laps.dropna()).rename("practice").reset_index()
        gaps.append(g.assign(meeting_key=s.meeting_key))
    best = (pd.concat(gaps).groupby(["meeting_key", "driver_number"])["practice"]
            .min().reset_index())
    return target.merge(best, on=["meeting_key", "driver_number"], how="left")


def add_form(target, index):
    """Past results, using only weekends before this one."""
    start = index.groupby("meeting_key")["date_start"].min()
    df = target.copy()
    df["weekend_start"] = pd.to_datetime(df["meeting_key"].map(start), utc=True)
    df["date"] = pd.to_datetime(
        df["session_key"].map(index.set_index("session_key")["date_start"]), utc=True)

    parts = []
    for when, g in df.groupby("weekend_start"):
        past = df[df["date"] < when].sort_values("date")
        # by name, not number: the champion can switch to number 1
        recent = past.groupby("name_acronym")["position"]
        g = g.copy()
        g["last_quali"] = g["name_acronym"].map(recent.last())
        g["form"] = g["name_acronym"].map(recent.apply(lambda p: p.tail(N_FORM).mean()))
        parts.append(g)
    return pd.concat(parts).sort_values(["date", "position"])


def build(target, index):
    df = add_form(add_practice(target, index), index)
    ranks = df.groupby("session_key")[["practice", "form"]].rank(na_option="bottom")
    df["practice_and_form"] = ranks.mean(axis=1)
    return df


def report(df):
    print(f"Drivers with no practice lap: {df['practice'].isna().mean():.1%}")
    scores = pd.concat([score_sessions(df, m).assign(method=m) for m in METHODS])
    scores["method"] = pd.Categorical(scores["method"], METHODS)
    cols = ["order", "pole", "top3", "q3"]
    for name, part in [("Normal weekends", scores[~scores["is_sprint"]]),
                       ("Sprint weekends", scores[scores["is_sprint"]])]:
        print(f"\n{name} (average per session)")
        table = part.groupby(["year", "method"], observed=True)[cols].mean()
        table["sessions"] = part.groupby(["year", "method"], observed=True).size()
        print(table.round(2).to_string())


if __name__ == "__main__":
    idx = pd.read_csv(DATA / "sessions.csv")
    report(build(pd.read_csv(DATA / "target.csv"), idx))
