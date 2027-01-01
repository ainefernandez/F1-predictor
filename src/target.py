"""Turn official qualifying results into one pace number per driver.

python src/target.py     writes data/processed/target.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INDEX = ROOT / "data" / "processed" / "sessions.csv"
TARGET = ROOT / "data" / "processed" / "target.csv"

PARTS = ["q1", "q2", "q3"]
WET = ["INTERMEDIATE", "WET"]


def track_gain(log_times):
    """How much quicker the track got in each part, compared with Q1.

    Uses the same drivers in both parts (driver fixed effects), and the
    median so one slow lap cannot distort it.
    """
    gain = {"q1": 0.0}
    for before, after in [("q1", "q2"), ("q2", "q3")]:
        change = (log_times[after] - log_times[before]).median()
        gain[after] = gain[before] + (0.0 if pd.isna(change) else change)
    return gain


def add_pace(result):
    """Gap to the quickest driver in %, with the track's improvement removed."""
    out = result.copy()
    log_times = np.log(out[PARTS].astype(float))
    gain = track_gain(log_times)
    adjusted = log_times - pd.Series(gain)
    last = adjusted.ffill(axis=1)["q3"]  # the last part where they set a time
    out["pace_gap_pct"] = 100 * (np.exp(last - last.min()) - 1)
    out["gain_q1_q3_pct"] = 100 * (np.exp(gain["q3"]) - 1)
    out["reached_q3"] = out["q3"].notna() | (out["position"] <= 10)
    return out


def driver_names(session, index):
    """Driver code and team, from this session or another one that weekend."""
    weekend = index[index["meeting_key"] == session.meeting_key]
    keys = [session.session_key] + weekend["session_key"].tolist()
    files = [RAW / "laps" / f"{k}.parquet" for k in keys]
    cols = ["driver_number", "name_acronym", "team_name"]
    names = pd.concat([pd.read_parquet(f, columns=cols) for f in files if f.exists()])
    return names.dropna().drop_duplicates("driver_number")


def is_wet(session_key):
    f = RAW / "laps" / f"{session_key}.parquet"
    if not f.exists():
        return None
    laps = pd.read_parquet(f).dropna(subset=["lap_duration", "compound"])
    return bool(laps["compound"].isin(WET).mean() > 0.2)


def build(index):
    rows = []
    quali = index[~index["session_name"].str.contains("Practice")]
    for s in quali.itertuples():
        r = pd.read_parquet(RAW / "result" / f"{s.session_key}.parquet")
        r = add_pace(r).merge(driver_names(s, index), on="driver_number", how="left")
        for col in ["year", "round", "location", "circuit_key", "session_name",
                    "is_sprint", "meeting_key", "session_key"]:
            r[col] = getattr(s, col)
        r["wet"] = is_wet(s.session_key)
        rows.append(r)
    cols = ["year", "round", "location", "session_name", "is_sprint", "wet",
            "driver_number", "name_acronym", "team_name", "position", *PARTS,
            "pace_gap_pct", "reached_q3", "gain_q1_q3_pct",
            "circuit_key", "meeting_key", "session_key"]
    return pd.concat(rows, ignore_index=True)[cols]


def report(df):
    print(f"{len(df)} rows, {df['session_key'].nunique()} sessions")
    print(f"No lap time: {df['pace_gap_pct'].isna().sum()}")
    print(f"No driver name: {df['name_acronym'].isna().sum()}")

    dupes = df.duplicated(["session_key", "driver_number"]).sum()
    print(f"Duplicates: {dupes}")

    match = [g["pace_gap_pct"].corr(g["position"], method="spearman")
             for _, g in df.groupby("session_key")]
    print(f"Match with official order: median {np.median(match):.3f}, worst {min(match):.3f}")

    low = pd.Series(match, index=[k for k, _ in df.groupby("session_key")]).nsmallest(6)
    worst = df.drop_duplicates("session_key").set_index("session_key").loc[low.index]
    print("\nLowest matches:")
    print(worst.assign(match=low.round(2))[
        ["year", "location", "session_name", "wet", "gain_q1_q3_pct", "match"]
    ].round(2).to_string(index=False))

    # Group drivers by their OTHER results that year. Grouping by this session's
    # result would mix up "held back in Q1" with "got lucky in Q3".
    d = df.copy()
    by_driver = d.groupby(["year", "driver_number"])["position"]
    others = by_driver.transform("count") - 1
    d["form"] = (by_driver.transform("sum") - d["position"]) / others.where(others > 0)
    d["group"] = np.where(d.groupby("session_key")["form"].rank() <= 6, "top 6", "rest")
    dry = d[d["wet"].eq(False) & d["q1"].notna() & d["q3"].notna()].copy()
    dry["own_gain"] = 100 * (dry["q3"] / dry["q1"] - 1)
    print("\nChange from Q1 to Q3 in the dry, % (negative = quicker):")
    print(dry.groupby(["year", "group"])["own_gain"].median().unstack().round(2))

    print("\nTypical gap to the quickest in the dry, %:")
    d = df[df["wet"].eq(False)]
    print(d.groupby(["year", "position"])["pace_gap_pct"].median()
          .unstack()[[1, 3, 5, 10, 15, 20]].round(2))


if __name__ == "__main__":
    target = build(pd.read_csv(INDEX))
    target.to_csv(TARGET, index=False)
    report(target)
