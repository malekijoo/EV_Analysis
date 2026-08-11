import pandas as pd
import numpy as np
from scipy import stats
import os

# ===============================
# Load data
# ===============================
DATA_PATH = os.path.join(os.path.dirname(__file__), "data.xlsx")
df = pd.read_excel(DATA_PATH)

# فقط سطرهایی که نوع Range Anxiety دارند
df_ra = df[df["range_anxiety_type"].notna()].copy()

# ===============================
# Baseline statistics (overall)
# ===============================
overall_mean = df_ra["sentiment"].mean()
overall_std = df_ra["sentiment"].std(ddof=1)

# ===============================
# Helper functions
# ===============================
def ci_95(series):
    series = series.dropna()
    n = series.count()
    if n < 2:
        return np.nan
    se = stats.sem(series)
    return se * stats.t.ppf(0.975, n - 1)

def cohens_d(group_mean, overall_mean, overall_std):
    if overall_std == 0 or np.isnan(overall_std):
        return np.nan
    return (group_mean - overall_mean) / overall_std

# ===============================
# GroupBy analysis
# ===============================
summary = (
    df_ra
    .groupby("range_anxiety_type")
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

# Cohen's d vs overall baseline
summary["cohens_d_vs_overall"] = summary["mean_sentiment"].apply(
    lambda x: cohens_d(x, overall_mean, overall_std)
)

# مرتب‌سازی: بدترین (منفی‌ترین) در بالا
summary = summary.sort_values("mean_sentiment").reset_index(drop=True)

# ===============================
# Save output
# ===============================
OUTPUT_PATH = os.path.join(
    os.path.dirname(__file__),
    "analysis_2_range_anxiety_type_sentiment_profile.xlsx"
)

summary.to_excel(OUTPUT_PATH, index=False)

print("Analysis 2 completed successfully")
print(summary)
