import requests
import pandas as pd

BASE = "https://api.openf1.org/v1"

def get(endpoint, **filters):
    """Ask OpenF1 for one endpoint and return the result as a DataFrame."""
    response = requests.get(f"{BASE}/{endpoint}", params=filters, timeout=30)
    response.raise_for_status()          # stop with a clear error if the request failed
    return pd.DataFrame(response.json())

# 1. Find the race
sessions = get("sessions", year=2024, location="Monza", session_name="Race")
print(sessions[["session_key", "location", "date_start"]])
if len(sessions) != 1:
    raise ValueError(f"Expected 1 session, got {len(sessions)}:\n{sessions}")

session_key = int(sessions["session_key"].iloc[0])


# 2. Pull the three tables for that race
laps    = get("laps",    session_key=session_key)
stints  = get("stints",  session_key=session_key)
drivers = get("drivers", session_key=session_key)

for name, df in [("laps", laps), ("stints", stints), ("drivers", drivers)]:
    print(f"\n=== {name}: {len(df)} rows ===")
    print(df.columns.tolist())
    print(df.head(3))


# Q1: which laps have no time?
missing = laps[laps["lap_duration"].isna()]
print("\nLaps with no time:", len(missing))
print(missing[["driver_number", "lap_number", "is_pit_out_lap"]])

# Q2: one driver's stints, in order (16 = Leclerc, who won)
print("\nLeclerc's stints:")
print(stints[stints["driver_number"] == 16].sort_values("stint_number")
      [["stint_number", "lap_start", "lap_end", "compound", "tyre_age_at_start"]])

# Q3: how old were the tyres when each stint started?
print("\nTyre age at stint start:")
print(stints["tyre_age_at_start"].value_counts().sort_index())

# Q4: which compounds, and how many stops did each driver make?
print("\nCompounds:")
print(stints["compound"].value_counts())
print("\nStints per driver:")
print(stints.groupby("driver_number")["stint_number"].max().value_counts())

# --- Race control: incorporating safety cars and flags into our checks ---
rc = get("race_control", session_key=session_key)
print(f"\n=== race_control: {len(rc)} rows ===")
print(rc.columns.tolist())
print(rc["category"].value_counts())

print("\nSafety car / VSC messages:")
print(rc[rc["category"] == "SafetyCar"][["lap_number", "message"]])

print("\nWhole-track flags:")
print(rc[(rc["category"] == "Flag") & (rc["scope"] == "Track")][["lap_number", "flag", "message"]])

print("\nYellow flags (any scope):")
yellows = rc[rc["flag"].isin(["YELLOW", "DOUBLE YELLOW"])]
print(yellows[["lap_number", "scope", "sector", "message"]])
# --- Everything that starts or ends a neutralised period, in time order ---
print("\nAll SC / VSC / yellow / red / clear messages, in order:")
mask = (rc["category"] == "SafetyCar") | rc["flag"].isin(
    ["YELLOW", "DOUBLE YELLOW", "CLEAR", "GREEN", "RED"])
print(rc[mask][["date", "lap_number", "category", "flag", "scope", "sector", "message"]]
      .to_string())

import sys; sys.path.insert(0, "src")
from openf1_loader import load_race

Monza = load_race(2024, "Monza")
print(Monza["TrackStatus"].value_counts())
print(Monza[Monza["TrackStatus"] != "1"][["Driver", "LapNumber", "TrackStatus"]].to_string())