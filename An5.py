import os
import pandas as pd
import numpy as np

# ===============================
# CONFIG
# ===============================
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data.xlsx")

OUT_DIFF = os.path.join(BASE_DIR, "analysis_5A_difference_table.xlsx")
OUT_MISMATCH = os.path.join(BASE_DIR, "analysis_5B_mismatch_rate.xlsx")
OUT_CORR = os.path.join(BASE_DIR, "analysis_5C_correlation_matrix.xlsx")

SUB_SENTIMENTS = [
    "user_type_sentiment",
    "climate_sentiment",
    "terrain_sentiment",
    "app_accuracy_sentiment",
    "ra_type_sentiment"
]

MISMATCH_THRESHOLD = 0.5

# ===============================
# LOAD DATA
# ===============================
df = pd.read_excel(DATA_PATH)

# ===============================
# BASE FILTER
# ===============================
df = df[df["sentiment"].notna()].copy()

# ===============================
# DIFFERENCE + MISMATCH CALC
# ===============================
records = []

for col in SUB_SENTIMENTS:
    d = df[["sentiment", col]].dropna().copy()
    if d.empty:
        continue

    d["diff"] = d[col] - d["sentiment"]

    d["sign_mismatch"] = np.sign(d[col]) != np.sign(d["sentiment"])
    d["magnitude_mismatch"] = d["diff"].abs() >= MISMATCH_THRESHOLD

    d["mismatch"] = d["sign_mismatch"] | d["magnitude_mismatch"]

    records.append({
        "dimension": col,
        "count": len(d),
        "mean_global_sentiment": d["sentiment"].mean(),
        "mean_sub_sentiment": d[col].mean(),
        "mean_difference": d["diff"].mean(),
        "mismatch_rate": d["mismatch"].mean()
    })

# ===============================
# SAVE MISMATCH TABLE
# ===============================
df_mismatch = pd.DataFrame(records)
df_mismatch.to_excel(OUT_MISMATCH, index=False)

# ===============================
# CORRELATION MATRIX
# ===============================
corr_cols = ["sentiment"] + SUB_SENTIMENTS
df_corr = df[corr_cols].dropna(how="any")
corr_matrix = df_corr.corr()
corr_matrix.to_excel(OUT_CORR)

# ===============================
# DIFFERENCE DISTRIBUTIONS
# ===============================
diff_tables = {}

for col in SUB_SENTIMENTS:
    d = df[["sentiment", col]].dropna().copy()
    if d.empty:
        continue
    d["difference"] = d[col] - d["sentiment"]
    diff_tables[col] = d["difference"]

df_diff = pd.DataFrame(diff_tables)
df_diff.to_excel(OUT_DIFF, index=False)

# ===============================
# DONE
# ===============================
print("Analysis 5 completed successfully.")
print("Saved outputs:")
print(OUT_MISMATCH)
print(OUT_CORR)
print(OUT_DIFF)
