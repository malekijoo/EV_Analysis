import pandas as pd
import numpy as np

DATA_PATH = "data.xlsx"

df = pd.read_excel(DATA_PATH)

overall_mean = df["sentiment"].mean()
overall_std = df["sentiment"].std(ddof=1)

d = df[df["accuracy_category"].notna()].copy()

summary = (
    d.groupby("accuracy_category")["sentiment"]
    .agg(["mean", "median", "count", "std"])
    .reset_index()
)

summary.rename(columns={
    "mean": "mean_sentiment",
    "median": "median_sentiment",
    "count": "n_obs"
}, inplace=True)

summary["ci_95"] = 1.96 * (summary["std"] / np.sqrt(summary["n_obs"]))
summary["ci_lower"] = summary["mean_sentiment"] - summary["ci_95"]
summary["ci_upper"] = summary["mean_sentiment"] + summary["ci_95"]

summary["cohens_d_vs_overall"] = (
    (summary["mean_sentiment"] - overall_mean) / overall_std
)

summary = summary.drop(columns=["std"])
summary = summary.sort_values("mean_sentiment")

summary.to_excel("AppAccuracy_Sentiment_Profile.xlsx", index=False)

print("App accuracy sentiment profile created.")
