import requests
import pandas as pd

BASE = "https://api.openf1.org/v1"


def _get(endpoint, **filters):
    response = requests.get(f"{BASE}/{endpoint}", params=filters, timeout=30)
    response.raise_for_status()
    return pd.DataFrame(response.json())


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

    # --- Stop if the race had neutralised periods we can't mark yet ---
    race_control = _get("race_control", session_key=key)
    neutralised = race_control[
        (race_control["category"] == "SafetyCar")
        | race_control["flag"].isin(["YELLOW", "DOUBLE YELLOW", "RED"])
    ]
    if not neutralised.empty:
        raise NotImplementedError(
            f"{location} {year} had safety car / yellow / red flag periods, and "
            "load_race can't mark those laps yet:\n"
            f"{neutralised[['lap_number', 'category', 'flag', 'message']]}"
        )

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
        "TrackStatus": "1",   # Safe: load_race stops above if any lap could be non-green
        "Deleted": False,     # OpenF1 doesn't report deleted laps
    })
    return out.reset_index(drop=True)