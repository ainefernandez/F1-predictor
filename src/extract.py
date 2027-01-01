"""Download practice and qualifying data from OpenF1.

python src/extract.py            all seasons
python src/extract.py 2026       one season

Safe to stop and re-run: finished sessions are skipped.
"""
import sys
from pathlib import Path

import pandas as pd

from openf1 import get, load_laps

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INDEX = ROOT / "data" / "processed" / "sessions.csv"

SEASONS = [2023, 2024, 2025, 2026]
QUALI = ["Qualifying", "Sprint Qualifying", "Sprint Shootout"]
WANTED = ["Practice 1", "Practice 2"] + QUALI  # no FP3: predictions go out on Friday


def build_index(sessions, now):
    """One row per finished session we want, with round number and sprint flag."""
    s = sessions.copy()
    s["date_start"] = pd.to_datetime(s["date_start"], utc=True, format="ISO8601")
    s["date_end"] = pd.to_datetime(s["date_end"], utc=True, format="ISO8601")
    if "is_cancelled" in s:
        s = s[~s["is_cancelled"].fillna(False).astype(bool)]

    # testing has no race, so numbering the races also drops it
    races = s[s["session_name"] == "Race"].sort_values("date_start")
    rounds = {m: i for i, m in enumerate(races["meeting_key"], start=1)}
    sprints = set(s.loc[s["session_name"] == "Sprint", "meeting_key"])

    s = s[s["session_name"].isin(WANTED) & s["meeting_key"].isin(rounds.keys())].copy()
    s = s[s["date_end"] < now - pd.Timedelta(minutes=30)]  # later than this is paid
    s["round"] = s["meeting_key"].map(rounds)
    s["is_sprint"] = s["meeting_key"].isin(sprints)

    cols = ["year", "round", "location", "session_name", "is_sprint",
            "date_start", "session_key", "meeting_key", "circuit_key"]
    return s.sort_values("date_start")[cols].reset_index(drop=True)


def split_quali_times(result):
    """Turn the [Q1, Q2, Q3] list into three columns."""
    out = result.drop(columns=["duration", "gap_to_leader"], errors="ignore").copy()
    if "position" in out:  # can hold text such as "RT" instead of a number
        out["position"] = pd.to_numeric(out["position"], errors="coerce")
    times = [d if isinstance(d, list) else [] for d in result["duration"]]
    for i, q in enumerate(["q1", "q2", "q3"]):
        out[q] = pd.to_numeric(
            pd.Series([t[i] if len(t) > i else None for t in times], index=out.index))
    return out


def save(df, kind, key):
    path = RAW / kind / f"{key}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def done_path(key, name):
    """The file saved last. If it exists, the session is complete."""
    kind = "result" if name in QUALI else "laps"
    return RAW / kind / f"{key}.parquet"


def download(key, name):
    try:
        laps = load_laps(key)
    except ValueError as e:
        if name not in QUALI:
            raise
        laps = None  # the target only needs the official result
        print(f"  note: {e}")
    for kind in ["weather", "race_control"]:
        df = get(kind, session_key=key)
        if not df.empty:
            save(df, kind, key)
    if name in QUALI:
        if laps is not None:
            save(laps, "laps", key)
        result = get("session_result", session_key=key)
        if result.empty:
            raise ValueError("No official result")
        save(split_quali_times(result), "result", key)
    else:
        save(laps, "laps", key)


def main(years):
    now = pd.Timestamp.now(tz="UTC")
    index = pd.concat([build_index(get("sessions", year=y), now) for y in years],
                      ignore_index=True)
    failed = []
    for i, row in enumerate(index.itertuples(), start=1):
        label = f"{row.year} R{row.round:02d} {row.location} {row.session_name}"
        if done_path(row.session_key, row.session_name).exists():
            continue
        try:
            download(row.session_key, row.session_name)
            print(f"[{i}/{len(index)}] {label}", flush=True)
        except Exception as e:
            failed.append(f"{label}: {e}")
            print(f"[{i}/{len(index)}] FAILED {label}: {e}", flush=True)

    if INDEX.exists():  # keep the seasons we did not ask for
        old = pd.read_csv(INDEX)
        index = pd.concat([old[~old["year"].isin(years)], index], ignore_index=True)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    index.sort_values(["year", "round", "session_key"]).to_csv(INDEX, index=False)

    print(f"\nDone. {len(failed)} failed.")
    for f in failed:
        print(" -", f)


if __name__ == "__main__":
    main([int(y) for y in sys.argv[1:]] or SEASONS)
