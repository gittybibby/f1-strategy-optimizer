import sys
import time

sys.path.insert(0, "src")
import pandas as pd
from openf1_loader import _get, load_race

races = _get("sessions", year=2024, session_name="Race")

rows = []
for location in races["location"]:
    try:
        laps = load_race(2024, location)
    except Exception as e:                 # one broken race shouldn't stop the whole survey
        print(f"Skipping {location}: {e}")
        continue

    clean = laps[laps["IsAccurate"] & (laps["TrackStatus"] == "1")]
    counts = clean["Compound"].value_counts()
    rows.append({"race": location, **counts.to_dict()})
    time.sleep(1)                          # 5 requests per race; go easy on the free API

summary = (pd.DataFrame(rows).set_index("race")
             .reindex(columns=["SOFT", "MEDIUM", "HARD"], fill_value=0)
             .fillna(0).astype(int)
             .sort_values("SOFT", ascending=False))
print(summary.to_string())