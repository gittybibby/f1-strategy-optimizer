import sys
import time

sys.path.insert(0, "src")
from openf1_loader import _get

# Every 2024 Grand Prix (session_name="Race" skips sprint races)
races = _get("sessions", year=2024, session_name="Race")

for _, race in races.iterrows():
    rc = _get("race_control", session_key=race["session_key"])
    sc = rc[rc["category"] == "SafetyCar"]
    if not sc.empty:
        print(f"\n=== {race['location']} ===")
        print(sc[["date", "lap_number", "message"]].to_string(index=False))
    time.sleep(0.5)   # be polite to the free API: don't fire 24 requests at once