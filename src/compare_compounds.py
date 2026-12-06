import sys
sys.path.insert(0, "src")
import numpy as np
from design_matrix import build_design_matrix
from openf1_loader import load_race

RACES = ["Barcelona", "Sakhir", "Zandvoort"]

for race in RACES:
    laps = load_race(2024, race)
    X, y, names, clean = build_design_matrix(laps)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ coef
    sigma2 = residuals @ residuals / (len(y) - X.shape[1])
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    print(f"\n=== {race} 2024: {len(clean)} clean laps, typical miss {np.sqrt(sigma2):.3f} s ===")

    # Wear rate for each tyre that was used enough to be in the model
    for compound in ("soft", "medium", "hard"):
        name = f"{compound}_tyre_life"
        if name in names:
            i = names.index(name)
            n = (clean["Compound"] == compound.upper()).sum()
            print(f"{compound:>7} wear: {coef[i]:+.3f} ± {se[i]:.3f} s per lap of tyre age  ({n} laps)")

    # How much faster the soft wears than the hard, with its own ± margin
    i, j = names.index("soft_tyre_life"), names.index("hard_tyre_life")
    diff = coef[i] - coef[j]
    diff_se = np.sqrt(cov[i, i] + cov[j, j] - 2 * cov[i, j])
    print(f"soft − hard: {diff:+.3f} ± {diff_se:.3f} s per lap")
    print(f"fuel effect: {coef[names.index('lap_number')]:+.3f} s per lap")
    ages = clean.groupby("Compound")["TyreLife"].agg(["median", "max"])
    print(ages.to_string())