import pandas as pd
import numpy as np
import os

# ===============================
# Load data
# ===============================
DATA_PATH = os.path.join(os.path.dirname(__file__), "data.xlsx")
df = pd.read_excel(DATA_PATH)

# ===============================
# Filter valid rows
# ===============================
df_int = df[
    df["range_anxiety_type"].notna() &
    df["usertype_category"].notna()
].copy()

# ===============================
# Interaction aggregation
# ===============================
interaction = (
    df_int
    .groupby(["range_anxiety_type", "usertype_category"])
    .agg(
        mean_sentiment=("sentiment", "mean"),
        median_sentiment=("sentiment", "median"),
        n_obs=("sentiment", "count")
    )
    .reset_index()
)

# ===============================
# Optional: minimum sample filter
# ===============================
MIN_N = 5
interaction["valid_sample"] = interaction["n_obs"] >= MIN_N

interaction_filtered = interaction[interaction["valid_sample"]].copy()

# ===============================
# Ranking: worst sentiment combinations
# ===============================
interaction_ranked = (
    interaction_filtered
    .sort_values("mean_sentiment")
    .reset_index(drop=True)
)

# ===============================
# Save outputs
# ===============================
OUT_MAIN = os.path.join(
    os.path.dirname(__file__),
    "analysis_3_ra_usertype_interaction_full.xlsx"
)

OUT_RANKED = os.path.join(
    os.path.dirname(__file__),
    "analysis_3_ra_usertype_interaction_ranked.xlsx"
)

interaction.to_excel(OUT_MAIN, index=False)
interaction_ranked.to_excel(OUT_RANKED, index=False)

print("Analysis 3 completed successfully")
print(interaction_ranked.head(10))
