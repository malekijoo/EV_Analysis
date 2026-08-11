import pandas as pd

# مسیر فایل
DATA_PATH = "data.xlsx"

# خواندن دیتا
df = pd.read_excel(DATA_PATH)

# فیلتر داده های معتبر
df1 = df[
    df["climate_category"].notna() &
    df["range_anxiety_type"].notna() &
    df["sentiment"].notna()
].copy()

# محاسبه آمار
table = (
    df1
    .groupby(["climate_category", "range_anxiety_type"])
    .agg(
        mean_sentiment=("sentiment", "mean"),
        median_sentiment=("sentiment", "median"),
        n_obs=("sentiment", "count")
    )
    .reset_index()
)

# رتبه بندی داخل هر climate
table["rank_within_climate"] = (
    table.groupby("climate_category")["mean_sentiment"]
    .rank(ascending=True, method="dense")
)

# رتبه بندی کلی
table["overall_rank"] = table["mean_sentiment"].rank(ascending=True, method="dense")

# مرتب سازی
table = table.sort_values(
    ["climate_category", "rank_within_climate"]
)

# ذخیره خروجی
table.to_excel("SA1_Climate_RA_Profile.xlsx", index=False)

print("SA1 Climate analysis completed.")
