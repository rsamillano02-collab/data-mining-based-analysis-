"""
generate_data.py
Synthetic dataset generator for the Bunawan flood / fertilizer / rice-yield capstone.

!! The values are SIMULATED (not real MAO/MDRRMO records). Use them only to test
   the dashboard. Replace with your real CSV via the sidebar uploader in app.py.

Run:  python generate_data.py   ->  creates bunawan_rice_data.csv (300 rows)
"""
import numpy as np
import pandas as pd

# 10 barangays of Bunawan, Agusan del Sur.
# Values are ASSUMED (flood propensity 0-1, soil/farming baseline bonus in t/ha),
# NOT measured facts about the real barangays.
BARANGAYS = {
    "Alegria":       (0.55, 0.10),
    "Bunawan Brook": (0.30, 0.25),
    "Consuelo":      (0.45, 0.05),
    "Imelda":        (0.35, 0.15),
    "Libertad":      (0.60, -0.05),
    "Mambalili":     (0.70, -0.10),
    "Nueva Era":     (0.25, 0.20),
    "Poblacion":     (0.20, 0.30),
    "San Marcos":    (0.50, 0.00),
    "San Teodoro":   (0.65, -0.05),
}

# fertilizer type -> (typical kg/ha, effectiveness multiplier)
FERTILIZERS = {
    "Urea (46-0-0)":            (95, 1.00),
    "Complete (14-14-14)":      (115, 1.05),
    "Ammonium Sulfate (21-0-0)": (85, 0.95),
    "Organic":                  (150, 0.90),
    "Urea + Complete":          (130, 1.10),
}


def generate_synthetic_data(n: int = 300, seed: int = 42, missing_rate: float = 0.02) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    names = list(BARANGAYS)
    barangay = np.repeat(names, n // len(names))            # 30 rows per barangay
    periods = [f"{y}-{s}" for y in range(2019, 2026) for s in ("Wet", "Dry")]
    season_year = rng.choice(periods, size=n)
    is_wet = np.array([p.endswith("Wet") for p in season_year])

    # Mean monthly rainfall (mm) during the season
    rainfall = np.where(is_wet, rng.normal(310, 85, n), rng.normal(150, 55, n)).clip(20, 600)

    # Flood exposure: barangay propensity + rainfall + noise
    prop = np.array([BARANGAYS[b][0] for b in barangay])
    score = prop + (rainfall - 200) / 400 + rng.normal(0, 0.15, n)
    level = np.where(score > 0.80, "High", np.where(score > 0.50, "Medium", "Low"))

    planted = (rng.gamma(4, 1.2, n) + 0.5).round(2)          # ha
    frac = np.select(
        [level == "Low", level == "Medium", level == "High"],
        [rng.uniform(0.0, 0.05, n), rng.uniform(0.05, 0.30, n), rng.uniform(0.30, 0.80, n)],
    )
    flooded = (planted * frac).round(2)

    ftypes = rng.choice(list(FERTILIZERS), size=n, p=[0.30, 0.25, 0.15, 0.10, 0.20])
    fert = np.array([rng.normal(FERTILIZERS[f][0], 25) for f in ftypes]).clip(30, 250)
    eff = np.array([FERTILIZERS[f][1] for f in ftypes])
    bonus = np.array([BARANGAYS[b][1] for b in barangay])

    # Yield (t/ha): diminishing returns to fertilizer, penalised by flooding and extreme rain
    fert_gain = eff * (0.030 * fert - 0.000105 * fert**2)
    penalty = 2.0 * frac + np.select([level == "Medium", level == "High"], [0.2, 0.5], 0.0)
    rain_pen = 0.002 * np.maximum(rainfall - 350, 0)
    yld = 2.4 + bonus + fert_gain - penalty - rain_pen + np.where(is_wet, 0.0, 0.2) + rng.normal(0, 0.35, n)

    df = pd.DataFrame({
        "barangay": barangay,
        "season_year": season_year,
        "flood_exposure_level": level,
        "flooded_area_ha": flooded,
        "fertilizer_type": ftypes,
        "fertilizer_kg_per_ha": fert.round(1),
        "planted_area_ha": planted,
        "rainfall_mm": rainfall.round(1),
        "yield_tons_per_ha": yld.clip(0.8, 7.5).round(2),
    }).sample(frac=1, random_state=seed).reset_index(drop=True)

    # Inject a few missing values (~2% per affected column; 3 missing yields)
    for col in ["flooded_area_ha", "fertilizer_kg_per_ha", "rainfall_mm", "fertilizer_type", "flood_exposure_level"]:
        idx = rng.choice(n, size=max(1, int(n * missing_rate)), replace=False)
        df.loc[idx, col] = np.nan
    df.loc[rng.choice(n, size=3, replace=False), "yield_tons_per_ha"] = np.nan
    return df


if __name__ == "__main__":
    data = generate_synthetic_data()
    data.to_csv("bunawan_rice_data.csv", index=False)
    print(f"Saved bunawan_rice_data.csv  shape={data.shape}")
    print(data.isna().sum()[data.isna().sum() > 0])
