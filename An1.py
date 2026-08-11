import pandas as pd
import numpy as np
from scipy import stats
import os

# ===============================
# Load data (same directory)
# ===============================
DATA_PATH = os.path.join(os.path.dirname(__file__), "data.xlsx")

df = pd.read_excel(DATA_PATH)

print("Data loaded successfully")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# ===============================
# Analysis 1
# Category sentiment profile
# ===============================

# فقط سطرهایی که category دارند
df_cat = df[df["category"].notna()].copy()

def ci_95(series):
    series = series.dropna()
    n = series.count()
    if n < 2:
        return np.nan
    se = stats.sem(series)
    return se * stats.t.ppf(0.975, n - 1)

summary = (
    df_cat
    .groupby("category")
    .agg(
        mean_sentiment=("sentiment", "mean"),
        median_sentiment=("sentiment", "median"),
        n_obs=("sentiment", "count"),
        ci_95=("sentiment", ci_95)
    )
    .reset_index()
)

summary["ci_lower"] = summary["mean_sentiment"] - summary["ci_95"]
summary["ci_upper"] = summary["mean_sentiment"] + summary["ci_95"]

summary = summary.sort_values("mean_sentiment").reset_index(drop=True)


OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "analysis_1_category_sentiment_profile.xlsx")
summary.to_excel(OUTPUT_PATH, index=False)

print("Analysis 1 completed successfully")
print(summary)
