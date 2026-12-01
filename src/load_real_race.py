import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, "src")
from design_matrix import build_design_matrix
from openf1_loader import load_race

laps = load_race(2024, "Monza")

print(len(laps))
print(laps["Compound"].value_counts())

X, y, names, clean = build_design_matrix(laps)
print(X.shape)
print(names)
print("Rank:", np.linalg.matrix_rank(X), "of", X.shape[1])
print(f"Kept {len(clean)} of {len(laps)} laps")

coef, *_ = np.linalg.lstsq(X, y, rcond=None)
results = dict(zip(names, coef))
for name, value in results.items():
    if not name.startswith("is_") or name in ("is_soft", "is_medium", "is_hard"):
        print(f"{name:>18}: {value:.3f}")

print(clean.groupby("Compound")["LapNumber"].agg(["count", "min", "median", "max"]))
print(clean.groupby("Compound")["TyreLife"].agg(["min", "median", "max"]))

residuals = y - X @ coef                                  # what the model got wrong on each lap
sigma2 = residuals @ residuals / (len(y) - X.shape[1])    # average squared miss (the noise)
cov = sigma2 * np.linalg.inv(X.T @ X)                     # how unsure each coefficient is
se = np.sqrt(np.diag(cov))

print(f"\nTypical miss per lap: {np.sqrt(sigma2):.3f} s")
for name, value, err in zip(names, coef, se):
    if not name.startswith("is_") or name in ("is_medium", "is_hard"):
        print(f"{name:>18}: {value:.3f} ± {err:.3f}")

# Uncertainty of the medium–hard gap itself
i, j = names.index("is_medium"), names.index("is_hard")
gap = coef[i] - coef[j]
gap_se = np.sqrt(cov[i, i] + cov[j, j] - 2 * cov[i, j])
print(f"\nmedium − hard: {gap:.3f} ± {gap_se:.3f} s")

# plotting
clean["residual"] = residuals          # actual − predicted, one per lap

# Average miss in 10-lap windows, split by compound
windows = pd.cut(clean["LapNumber"], bins=[1, 10, 20, 30, 40, 53])
print(clean.groupby([windows, "Compound"], observed=True)["residual"]
           .agg(["count", "mean"]).round(3))

# fit both versions and compare them:
for curved in (False, True):
    Xc, yc, names_c, clean_c = build_design_matrix(laps, curved=curved)
    coef_c, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
    r = dict(zip(names_c, coef_c))
    print(f"\ncurved={curved}")
    for name in names_c:
        if "tyre_life" in name or name in ("is_medium", "is_hard", "lap_number"):
            print(f"{name:>22}: {r[name]:.4f}")
    print(f"{'medium − hard':>22}: {r['is_medium'] - r['is_hard']:.3f}")

    resid_c = yc - Xc @ coef_c
    miss = np.sqrt(resid_c @ resid_c / (len(yc) - Xc.shape[1]))
    print(f"{'typical miss':>22}: {miss:.3f}")

    for age in (5, 10, 15):
        med = r["is_medium"] + r["medium_tyre_life"] * age + r.get("medium_tyre_life_sq", 0) * age**2
        hrd = r["is_hard"]   + r["hard_tyre_life"]   * age + r.get("hard_tyre_life_sq", 0)   * age**2
        print(f"{f'age {age}: med − hard':>22}: {med - hrd:.3f}")

# Same thing as a picture
by_lap = clean.groupby(["LapNumber", "Compound"])["residual"].mean().unstack()
by_lap.plot(marker="o", markersize=3)
plt.axhline(0, color="grey", linewidth=1)
plt.ylabel("actual − predicted (s)")
plt.title("Monza 2024: model error by lap")
plt.savefig("residuals_by_lap.png", dpi=120)
# plot against tyre age instead of lap number
# Lap number mixes two things: a medium on lap 40 might be 3 laps old or 20 laps old
# tyre wear depends on tyre age, so now i plot the misses against that
by_age = clean.groupby(["TyreLife", "Compound"])["residual"].mean().unstack()
by_age.plot(marker="o", markersize=3)
plt.axhline(0, color="grey", linewidth=1)
plt.xlabel("Tyre age (laps)")
plt.ylabel("actual − predicted (s)")
plt.title("Monza 2024: model error by tyre age")
plt.savefig("residuals_by_tyre_age.png", dpi=120)
plt.show()

