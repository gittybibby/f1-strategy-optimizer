import json
import time
from pathlib import Path

import requests
import pandas as pd

BASE = "https://api.openf1.org/v1"

# Saved API responses, so each request only ever hits OpenF1 once.
CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "openf1"

# TrackStatus codes, matching FastF1's so build_design_matrix understands them.
# "1" means green; anything else gets the lap dropped from the model.
GREEN, YELLOW, SAFETY_CAR, RED, VSC = "1", "2", "4", "5", "6"


def _get(endpoint, **filters):
    """Fetch one OpenF1 endpoint, reusing a saved copy if we've asked before."""
    key = "_".join(f"{k}={v}" for k, v in sorted(filters.items()))
    path = CACHE_DIR / endpoint / f"{key}.json"
    if path.exists():
        return pd.DataFrame(json.loads(path.read_text()))

    for attempt in range(6):
        response = requests.get(f"{BASE}/{endpoint}", params=filters, timeout=30)
        if response.status_code != 429:
            break
        wait = 2 ** attempt                      # 1, 2, 4, 8, 16, 32 seconds
        print(f"OpenF1 rate limit hit, waiting {wait}s...")
        time.sleep(wait)
    response.raise_for_status()

    data = response.json()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return pd.DataFrame(data)

def _flag_windows(race_control):
    """Return one row per neutralised period: columns start, end, status."""
    rc = race_control.copy()
    rc["date"] = pd.to_datetime(rc["date"], utc=True, format="ISO8601")
    rc = rc.sort_values("date")
    last_message = rc["date"].max()   # fallback end if a period is never closed

    windows = []

    # --- Yellows: each one ends at the next CLEAR for the same sector ---
    yellows = rc[rc["flag"].isin(["YELLOW", "DOUBLE YELLOW"])]
    clears = rc[(rc["flag"] == "CLEAR") & (rc["scope"] == "Sector")]
    for _, y in yellows.iterrows():
        same_sector = clears[(clears["sector"] == y["sector"])
                             & (clears["date"] > y["date"])]
        end = last_message if same_sector.empty else same_sector["date"].iloc[0]
        windows.append({"start": y["date"], "end": end, "status": YELLOW})

    # --- Red flags: each one ends at the next whole-track CLEAR or GREEN ---
    track_resume = rc[(rc["scope"] == "Track") & rc["flag"].isin(["CLEAR", "GREEN"])]
    for _, r in rc[rc["flag"] == "RED"].iterrows():
        later = track_resume[track_resume["date"] > r["date"]]
        end = last_message if later.empty else later["date"].iloc[0]
        windows.append({"start": r["date"], "end": end, "status": RED})

    # --- Safety car / VSC: from "DEPLOYED" to the next message saying it's ending ---
    # Checked against every 2024 race with an SC/VSC (see find_sc_races.py).
    # Known limit: if a red flag interrupts an SC with no "IN THIS LAP" message
    # (São Paulo 2024), the window runs to the next ending and over-drops laps.
    sc = rc[rc["category"] == "SafetyCar"]
    msg = sc["message"].str.upper()
    deployed = sc[msg.str.contains("DEPLOYED")]
    ending = sc[msg.str.contains("ENDING|IN THIS LAP")]
    for _, d in deployed.iterrows():
        later = ending[ending["date"] > d["date"]]
        end = last_message if later.empty else later["date"].iloc[0]
        status = VSC if "VIRTUAL" in d["message"].upper() else SAFETY_CAR
        windows.append({"start": d["date"], "end": end, "status": status})

    return pd.DataFrame(windows, columns=["start", "end", "status"])


def _track_status(laps, windows):
    """Give each lap "1" if it was fully green, otherwise the code of the first period it overlaps."""
    lap_start = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    lap_end = lap_start + pd.to_timedelta(laps["lap_duration"], unit="s")
    # When periods overlap, label the lap with the most serious one.
    priority = {RED: 0, SAFETY_CAR: 1, VSC: 2, YELLOW: 3}
    windows = windows.sort_values("status", key=lambda s: s.map(priority))

    status = pd.Series(GREEN, index=laps.index)
    for _, w in windows.iterrows():
        # Two time ranges overlap if each one starts before the other ends.
        overlaps = (lap_start < w["end"]) & (lap_end > w["start"])
        status[overlaps & (status == GREEN)] = w["status"]

    # If we don't know when a lap happened, we can't prove it was green.
    status[lap_start.isna() | lap_end.isna()] = YELLOW
    return status


def load_race(year, location):
    """Return one race's laps in the same format FastF1 used, ready for build_design_matrix."""

    # --- Find the race (exactly one, or stop) ---
    sessions = _get("sessions", year=year, location=location, session_name="Race")
    if len(sessions) != 1:
        raise ValueError(f"Expected 1 session, got {len(sessions)}:\n{sessions}")
    key = int(sessions["session_key"].iloc[0])

    laps = _get("laps", session_key=key)
    stints = _get("stints", session_key=key)
    drivers = _get("drivers", session_key=key)

    # --- Mark laps that overlap a yellow / red / SC / VSC period ---
    race_control = _get("race_control", session_key=key)
    windows = _flag_windows(race_control)
    laps["track_status"] = _track_status(laps, windows)
    flagged = (laps["track_status"] != GREEN).sum()
    print(f"{location} {year}: {len(windows)} flag period(s), "
          f"{flagged} of {len(laps)} laps not fully green")

    # --- Join 1: give each lap its stint ---
    stint_cols = ["driver_number", "stint_number", "lap_start", "lap_end",
                  "compound", "tyre_age_at_start"]
    merged = laps.merge(stints[stint_cols], on="driver_number")
    in_stint = (merged["lap_number"] >= merged["lap_start"]) & \
               (merged["lap_number"] <= merged["lap_end"])
    merged = merged[in_stint]

    if merged.duplicated(["driver_number", "lap_number"]).any():
        raise ValueError("Some laps matched more than one stint")
    lost = len(laps) - len(merged)
    if lost:
        print(f"Note: {lost} lap(s) didn't fall inside any stint and were dropped")

    # --- Join 2: driver number -> three-letter code ---
    merged = merged.merge(drivers[["driver_number", "name_acronym"]], on="driver_number")

    # --- Work out which laps to trust ---
    last_stint = merged.groupby("driver_number")["stint_number"].transform("max")
    is_in_lap = (merged["lap_number"] == merged["lap_end"]) & \
                (merged["stint_number"] < last_stint)
    is_out_lap = merged["is_pit_out_lap"].fillna(False).astype(bool)

    is_accurate = ((merged["lap_number"] > 1)       # standing start lap is much slower
                   & ~is_out_lap
                   & ~is_in_lap
                   & merged["lap_duration"].notna())

    # --- Build FastF1-style columns ---
    out = pd.DataFrame({
        "Driver": merged["name_acronym"],
        "LapNumber": merged["lap_number"],
        "Compound": merged["compound"],
        "TyreLife": merged["tyre_age_at_start"]
                    + (merged["lap_number"] - merged["lap_start"]) + 1,
        "LapTime": pd.to_timedelta(merged["lap_duration"], unit="s"),
        "IsAccurate": is_accurate,
        "TrackStatus": merged["track_status"],   # "1" = green; build_design_matrix drops the rest
        "Deleted": False,     # OpenF1 doesn't report deleted laps
    })
    return out.reset_index(drop=True)