import pandas as pd

DATA_PATH = "data.xlsx"

df = pd.read_excel(DATA_PATH)

df2 = df[
    df["terrain_category"].notna() &
    df["range_anxiety_type"].notna() &
    df["sentiment"].notna()
].copy()

table = (
    df2
    .groupby(["terrain_category", "range_anxiety_type"])
    .agg(
        mean_sentiment=("sentiment", "mean"),
        median_sentiment=("sentiment", "median"),
        n_obs=("sentiment", "count")
    )
    .reset_index()
)

table["rank_within_terrain"] = (
    table.groupby("terrain_category")["mean_sentiment"]
    .rank(ascending=True, method="dense")
)

table["overall_rank"] = table["mean_sentiment"].rank(ascending=True, method="dense")

table = table.sort_values(
    ["terrain_category", "rank_within_terrain"]
)

table.to_excel("SA2_Terrain_RA_Profile.xlsx", index=False)

print("SA2 Terrain analysis completed.")
