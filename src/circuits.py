"""How well does this kind of circuit suit each driver?

python src/circuits.py     downloads the history and prints each driver's best tracks

Uses every qualifying since 2012 from f1db (github.com/f1db/f1db, CC BY 4.0).
A driver's score is how many places better or worse than their form they were
at circuits like this one. 0 = no difference, negative = better than usual.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "f1db"
URL = "https://github.com/f1db/f1db/releases/latest/download/f1db-csv.zip"
FILES = ["f1db-races", "f1db-races-qualifying-results", "f1db-drivers"]

FIRST_YEAR = 2012
HALF_LIFE = 6  # same as in features.py
MEMORY = 40  # races to look back
CAUTION = 3  # pulls scores based on few races towards 0


def download():
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    RAW.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for name in FILES:
            (RAW / f"{name}.csv").write_bytes(z.read(f"{name}.csv"))


def load_history():
    if not all((RAW / f"{f}.csv").exists() for f in FILES):
        download()
    races, quali, drivers = (pd.read_csv(RAW / f"{f}.csv", low_memory=False) for f in FILES)

    races = races[races["year"] >= FIRST_YEAR].copy()
    races["date"] = pd.to_datetime(races["date"]).astype("datetime64[ns]")
    races["density"] = races["turns"] / races["courseLength"]
    races["street"] = (races["circuitType"] == "STREET").astype(float)
    shape = races[["density", "street", "courseLength"]]
    races[["density", "street", "courseLength"]] = (shape - shape.mean()) / shape.std()
    races = races.rename(columns={"id": "raceId"})

    names = drivers.set_index("id")["abbreviation"]
    quali = quali[["raceId", "driverId", "positionDisplayOrder"]].merge(
        races[["raceId", "date", "circuitId", "density", "street", "courseLength"]])
    quali["driver"] = quali["driverId"].map(names)
    return races.sort_values("date"), add_vs_form(quali)


def add_vs_form(quali):
    """Place from 0 (pole) to 1 (last), minus the driver's form before that race."""
    df = quali.sort_values("date").copy()
    place = df.groupby("raceId")["positionDisplayOrder"]
    df["place"] = (place.rank() - 1) / (place.transform("count") - 1)
    form = df.groupby("driverId")["place"].transform(
        lambda p: p.shift().ewm(halflife=HALF_LIFE).mean())
    return df.assign(vs_form=df["place"] - form).dropna(subset=["vs_form"])


def circuit_fit(quali, race):
    """Score per driver for one race, using only earlier races."""
    shape = ["density", "street", "courseLength"]
    past = quali[quali["date"] < race["date"]].groupby("driver").tail(MEMORY)
    distance = ((past[shape] - race[shape].astype(float)) ** 2).sum(axis=1)
    alike = np.exp(-distance)
    total = (alike * past["vs_form"]).groupby(past["driver"]).sum()
    return total / (alike.groupby(past["driver"]).sum() + CAUTION)


def add_circuit_fit(df, index, races, quali):
    """Adds `circuit_fit` to the feature table, matching races by date."""
    last = pd.to_datetime(index.groupby("meeting_key")["date_start"].max(),
                          utc=True, format="ISO8601").dt.tz_localize(None)
    parts = []
    for meeting, weekend in df.groupby("meeting_key", sort=False):
        days = (races["date"] - last[meeting]).abs()
        if days.min() > pd.Timedelta(days=4):
            raise ValueError(f"No race in f1db near {last[meeting]:%Y-%m-%d}. "
                             "Delete data/raw/f1db to download it again.")
        score = circuit_fit(quali, races.loc[days.idxmin()])
        parts.append(weekend.assign(
            circuit_fit=weekend["name_acronym"].map(score).fillna(0)))
    return pd.concat(parts)


if __name__ == "__main__":
    download()
    _, history = load_history()
    seen = history[history["date"].dt.year < 2026]  # 2026 is the final exam
    recent = seen.loc[seen["date"].dt.year == 2025, "driver"].unique()
    best = (seen[seen["driver"].isin(recent)].groupby(["driver", "circuitId"])["vs_form"]
            .agg(["count", "mean"]).query("count >= 4").reset_index())
    best["places_vs_form"] = (19 * best["mean"]).round(1)
    print("Circuits where drivers beat their own form most (4+ visits, up to 2025):")
    print(best.nsmallest(12, "mean")[["driver", "circuitId", "count", "places_vs_form"]]
          .to_string(index=False))
