"""Build one row of features per driver and qualifying session.

python src/features.py     writes data/processed/features.csv

Every feature uses only what is known on Friday: that weekend's FP1/FP2 and
results from earlier weekends.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import circuits

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data" / "processed"

WET = ["INTERMEDIATE", "WET"]
MAX_GAP = 5.0  # bigger gaps are traffic or crashes, not pace
N_FORM = 5  # qualifying sessions used for form
N_MATE = 10  # qualifying sessions used for the teammate gap
HALF_LIFE = 6  # a result counts half as much after 6 more qualifying sessions

GROUPS = {
    "practice": ["best_gap", "soft_gap", "ideal_gap",
                 "best_rank", "ideal_rank", "team_rank"],
    "form": ["driver_form", "team_form", "driver_places", "team_places"],
    "teammate": ["mate_gap"],
    "circuit": ["circuit_fit"],
    "quality": ["practice_laps", "practice_wet", "has_fp2", "season_sessions"],
}
FEATURES = [f for group in GROUPS.values() for f in group]

# same team, new name
TEAMS = {
    "AlphaTauri": "Racing Bulls", "RB": "Racing Bulls",
    "Alfa Romeo": "Audi", "Kick Sauber": "Audi",
}
# race control words it two ways: with the lap time, or with only the lap number
DELETED_TIME = r"CAR (\d+) .*?TIME (?:(\d+):)?(\d+\.\d+) DELETED"
DELETED_LAP = r"CAR (\d+) .*?LAP DELETED .*?LAP (\d+)"
LAP_SHIFT = -1  # OpenF1 lap number minus race control lap number, measured


# ---------- practice ----------

def drop_deleted(laps, messages):
    """Remove laps that race control deleted."""
    t = messages.str.extract(DELETED_TIME).dropna(subset=[0, 2]).astype(float)
    times = set(zip(t[0], (t[1].fillna(0) * 60 + t[2]).round(3)))
    n = messages.str.extract(DELETED_LAP).dropna().astype(float)
    numbers = set(zip(n[0], n[1] + LAP_SHIFT))
    keep = [(car, round(time, 3)) not in times and (car, lap) not in numbers
            for car, time, lap in zip(laps["driver_number"], laps["lap_duration"],
                                      laps["lap_number"])]
    return laps[pd.Series(keep, index=laps.index, dtype=bool)]


def gap(times):
    return (100 * (times / times.min() - 1)).clip(upper=MAX_GAP)


def practice_features(laps):
    """One practice session: gaps to the quickest driver, in %."""
    by_driver = laps.groupby("driver_number")
    out = pd.DataFrame({"best_gap": gap(by_driver["lap_duration"].min())})

    soft = laps[laps["compound"] == "SOFT"]
    out["soft_gap"] = gap(soft.groupby("driver_number")["lap_duration"].min())

    sectors = [f"duration_sector_{i}" for i in (1, 2, 3)]
    out["ideal_gap"] = gap(by_driver[sectors].min().sum(axis=1, min_count=3))

    quick = laps["lap_duration"] < 1.07 * laps["lap_duration"].min()
    out["practice_laps"] = laps[quick].groupby("driver_number").size()
    out["practice_laps"] = out["practice_laps"].fillna(0)
    return out.reset_index()


def load_practice(session):
    laps = pd.read_parquet(RAW / "laps" / f"{session.session_key}.parquet")
    laps = laps.dropna(subset=["lap_duration"])
    wet = laps["compound"].isin(WET).mean() > 0.2 if len(laps) else True
    laps = laps[~laps["is_pit_out_lap"].fillna(False).astype(bool)]

    control = RAW / "race_control" / f"{session.session_key}.parquet"
    if control.exists():
        laps = drop_deleted(laps, pd.read_parquet(control)["message"].fillna(""))
    return practice_features(laps).assign(
        meeting_key=session.meeting_key, session_name=session.session_name,
        practice_wet=float(wet))


def combine_practice(sessions):
    """Best of FP1 and FP2. A wet session only counts if there is no dry one."""
    df = sessions.copy()
    keys = ["meeting_key", "driver_number"]
    has_fp2 = (df.assign(has_fp2=(df["session_name"] == "Practice 2").astype(float))
               .groupby(keys)["has_fp2"].max())
    driest = df.groupby(keys)["practice_wet"].transform("min")
    df = df[df["practice_wet"] == driest]
    out = df.groupby(keys).agg({"best_gap": "min", "soft_gap": "min", "ideal_gap": "min",
                                "practice_laps": "sum", "practice_wet": "min"})
    return out.join(has_fp2).reset_index()


def add_ranks(df):
    """Practice order from 0 (quickest) to 1 (slowest), plus the team's average."""
    out = df.copy()
    session = out.groupby("session_key")
    out["best_rank"] = session["best_gap"].rank(pct=True)
    out["ideal_rank"] = session["ideal_gap"].rank(pct=True)
    out["team_rank"] = out.groupby(["session_key", "team"])["ideal_rank"].transform("mean")
    return out


# ---------- history ----------

def recent(values):
    """Average where newer results count more."""
    return values.ewm(halflife=HALF_LIFE).mean().iloc[-1]


def history_features(target, index):
    """Form and teammate gap, using only weekends before this one."""
    df = target.copy()
    start = index.groupby("meeting_key")["date_start"].min()
    dates = index.set_index("session_key")["date_start"]
    df["weekend_start"] = pd.to_datetime(df["meeting_key"].map(start), utc=True)
    df["date"] = pd.to_datetime(df["session_key"].map(dates), utc=True)
    df["team"] = df["team_name"].replace(TEAMS)
    df["gap"] = df["pace_gap_pct"].clip(upper=MAX_GAP)

    cars = df.groupby(["session_key", "team"])["gap"]
    both = cars.transform("count") == 2
    df["vs_mate"] = (2 * (df["gap"] - cars.transform("mean"))).where(both)

    # finishing place from 0 (pole) to 1 (last), so 20 and 22 cars compare
    place = df.groupby("session_key")["position"]
    df["place"] = (place.rank() - 1) / (place.transform("count") - 1)
    df["team_place"] = df.groupby(["session_key", "team"])["place"].transform("mean")

    parts = []
    for when, weekend in df.groupby("weekend_start"):
        past = df[df["date"] < when].sort_values("date")
        team_best = past.groupby(["team", "date"])["gap"].min()
        w = weekend.copy()
        w["driver_form"] = w["name_acronym"].map(
            past.groupby("name_acronym")["gap"].apply(lambda g: g.tail(N_FORM).mean()))
        w["team_form"] = w["team"].map(
            team_best.groupby("team").apply(lambda g: g.tail(N_FORM).mean()))
        w["mate_gap"] = w["name_acronym"].map(
            past.groupby("name_acronym")["vs_mate"].apply(
                lambda g: g.dropna().tail(N_MATE).mean()))
        w["driver_places"] = w["name_acronym"].map(
            past.groupby("name_acronym")["place"].apply(recent))
        w["team_places"] = w["team"].map(
            past.drop_duplicates(["team", "session_key"])
            .groupby("team")["team_place"].apply(recent))
        this_year = past[past["year"] == w["year"].iloc[0]]
        w["season_sessions"] = this_year["session_key"].nunique()
        parts.append(w)
    return pd.concat(parts).drop(columns=["weekend_start", "gap", "vs_mate",
                                          "place", "team_place"])


def build(target, index):
    practice = index[index["session_name"].str.contains("Practice")]
    sessions = pd.concat([load_practice(s) for s in practice.itertuples()],
                         ignore_index=True)
    df = history_features(target, index).merge(
        combine_practice(sessions), on=["meeting_key", "driver_number"], how="left")
    df["soft_gap"] = df["soft_gap"].fillna(df["best_gap"])
    df["practice_laps"] = df["practice_laps"].fillna(0)
    df = circuits.add_circuit_fit(df, index, *circuits.load_history())
    return add_ranks(df).sort_values(["date", "position"]).reset_index(drop=True)


def report(df):
    print(f"{len(df)} rows, {len(FEATURES)} features")
    print("Teams:", ", ".join(sorted(df["team"].unique())))

    seen = df[df["year"] < 2026]  # 2026 is the final exam
    rows = []
    for name, group in GROUPS.items():
        for f in group:
            per_session = [g[f].corr(g["pace_gap_pct"], method="spearman")
                           for _, g in seen.groupby("session_key") if g[f].nunique() > 1]
            rows.append({"group": name, "feature": f,
                         "missing_%": round(100 * df[f].isna().mean(), 1),
                         "median": round(seen[f].median(), 2),
                         "link_to_quali": round(np.nanmedian(per_session), 2)
                         if per_session else np.nan})
    print("\nLink to qualifying pace, 2023-2025 (1 = same order, 0 = none):")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    features = build(pd.read_csv(DATA / "target.csv"), pd.read_csv(DATA / "sessions.csv"))
    features.to_csv(DATA / "features.csv", index=False)
    report(features)
