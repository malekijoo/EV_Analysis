import os
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols

# ===============================
# CONFIG
# ===============================
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data.xlsx")

OUT_CLIMATE = os.path.join(BASE_DIR, "analysis_4A_RA_Climate_ANOVA.xlsx")
OUT_TERRAIN = os.path.join(BASE_DIR, "analysis_4B_RA_Terrain_ANOVA.xlsx")

# ===============================
# LOAD DATA
# ===============================
df = pd.read_excel(DATA_PATH)

# ===============================
# COMMON CLEANING FUNCTION
# ===============================
def clean_for_anova(df, cols):
    d = df.copy()
    for c in cols:
        d = d[d[c].notna()]
        d = d[~d[c].astype(str).str.contains("Unclear", case=False, na=False)]
    d = d[d["sentiment"].notna()]
    return d

# ======================================================
# ANALYSIS 4A: RANGE ANXIETY × CLIMATE
# ======================================================
df_climate = clean_for_anova(
    df,
    ["range_anxiety_type", "climate_category"]
)

model_climate = ols(
    "sentiment ~ C(range_anxiety_type) * C(climate_category)",
    data=df_climate
).fit()

anova_climate = sm.stats.anova_lm(model_climate, typ=2)
anova_climate.to_excel(OUT_CLIMATE)

print("\n=== Analysis 4A: RA × Climate ===")
print(anova_climate)

# ======================================================
# ANALYSIS 4B: RANGE ANXIETY × TERRAIN
# ======================================================
df_terrain = clean_for_anova(
    df,
    ["range_anxiety_type", "terrain_category"]
)

model_terrain = ols(
    "sentiment ~ C(range_anxiety_type) * C(terrain_category)",
    data=df_terrain
).fit()

anova_terrain = sm.stats.anova_lm(model_terrain, typ=2)
anova_terrain.to_excel(OUT_TERRAIN)

print("\n=== Analysis 4B: RA × Terrain ===")
print(anova_terrain)

# ===============================
# DONE
# ===============================
print("\nAnalysis 4 completed successfully.")
print("Saved files:")
print(OUT_CLIMATE)
print(OUT_TERRAIN)
