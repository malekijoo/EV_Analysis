import pandas as pd

DATA_PATH = "data.xlsx"

df = pd.read_excel(DATA_PATH)

df3 = df[
    df["accuracy_category"].notna() &
    df["range_anxiety_type"].notna() &
    df["sentiment"].notna()
].copy()

table = (
    df3
    .groupby(["accuracy_category", "range_anxiety_type"])
    .agg(
        mean_sentiment=("sentiment", "mean"),
        median_sentiment=("sentiment", "median"),
        n_obs=("sentiment", "count")
    )
    .reset_index()
)

table["rank_within_accuracy"] = (
    table.groupby("accuracy_category")["mean_sentiment"]
    .rank(ascending=True, method="dense")
)

table["overall_rank"] = table["mean_sentiment"].rank(ascending=True, method="dense")

table = table.sort_values(
    ["accuracy_category", "rank_within_accuracy"]
)

table.to_excel("SA3_AppAccuracy_RA_Profile.xlsx", index=False)

print("SA3 App accuracy analysis completed.")
