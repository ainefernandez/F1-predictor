import time

import pandas as pd
import requests

BASE = "https://api.openf1.org/v1"


def get(endpoint, **params):
    for attempt in range(5):
        r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=30)
        time.sleep(2.1)  # stay under 30 requests/min
        if r.status_code == 404:  # OpenF1 has nothing for this request
            return pd.DataFrame()
        if r.status_code != 429:
            r.raise_for_status()
            return pd.DataFrame(r.json())
        time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"Still rate-limited: {endpoint}")


def load_laps(session_key):
    laps = get("laps", session_key=session_key)
    if laps.empty:
        raise ValueError(f"No laps for session {session_key}")
    drivers = get("drivers", session_key=session_key)
    stints = get("stints", session_key=session_key)

    laps = laps.merge(
        drivers[["driver_number", "name_acronym", "team_name"]],
        on="driver_number", how="left")

    if stints.empty:
        return laps.assign(compound=None, tyre_life=float("nan"))

    # one row per lap in each stint, so compound joins cleanly
    st = stints.dropna(subset=["lap_start", "lap_end"]).copy()
    st["lap_number"] = [list(range(int(a), int(b) + 1))
                        for a, b in zip(st["lap_start"], st["lap_end"])]
    st = st.explode("lap_number").dropna(subset=["lap_number"])
    st["lap_number"] = st["lap_number"].astype(int)
    st["tyre_life"] = st["tyre_age_at_start"] + st["lap_number"] - st["lap_start"]
    st = st.drop_duplicates(["driver_number", "lap_number"], keep="last")

    return laps.merge(
        st[["driver_number", "lap_number", "compound", "tyre_life"]],
        on=["driver_number", "lap_number"], how="left")


if __name__ == "__main__":
    s = get("sessions", year=2026, location="Austin", session_name="Practice 2")
    df = load_laps(int(s.iloc[0]["session_key"]))
    print(df.shape)
    print(df.groupby("name_acronym")["lap_duration"].min().sort_values().head(10))
    print(df["compound"].value_counts(dropna=False))
