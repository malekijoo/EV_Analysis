import pandas as pd

DATA_PATH = "data.xlsx"

df = pd.read_excel(DATA_PATH)

df4 = df[
    df["climate_category"].notna() &
    df["terrain_category"].notna() &
    df["range_anxiety_type"].notna() &
    df["sentiment"].notna()
].copy()

table = (
    df4
    .groupby(["climate_category", "terrain_category", "range_anxiety_type"])
    .agg(
        mean_sentiment=("sentiment", "mean"),
        n_obs=("sentiment", "count")
    )
    .reset_index()
)

table["overall_rank"] = table["mean_sentiment"].rank(ascending=True, method="dense")

table = table.sort_values("overall_rank")

table.to_excel("SA4_Climate_Terrain_RA_Interaction.xlsx", index=False)

print("SA4 Interaction analysis completed.")
