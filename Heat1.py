import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# ----------------------------
# Settings
# ----------------------------
DATA_FILE_NAME = "data.xlsx"
SENT_COL = "sentiment"

RA_COL = "range_anxiety_type"
TERR_COL = "terrain_category"
CLIM_COL = "climate_category"
ACC_COL = "accuracy_category"

EXCLUDE_TOKENS = {"unclear", "nan", "none", "not mentioned", "(blank)", "blank", ""}

# ----------------------------
# Custom color map (your palette)
# ----------------------------
RA_COLORS = [
    (120/255, 200/255, 65/255),    # #78C841
    (180/255, 229/255, 13/255),    # #B4E50D
    (255/255, 155/255, 47/255),    # #FF9B2F
    (251/255, 65/255, 65/255)      # #FB4141
]

RA_CMAP = LinearSegmentedColormap.from_list(
    "ra_sentiment_palette",
    RA_COLORS,
    N=256
)

# ----------------------------
# Global font settings (Helvetica preferred)
# ----------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans", "sans-serif"],
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "figure.titlesize": 16,
})

# ----------------------------
# Helpers
# ----------------------------
def script_dir() -> Path:
    return Path(__file__).resolve().parent

def find_data_path() -> Path:
    p = script_dir() / DATA_FILE_NAME
    if p.exists():
        return p
    raise FileNotFoundError(f"Cannot find {DATA_FILE_NAME} in {script_dir()}")

def norm_token(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().lower()

def keep_value(x) -> bool:
    return norm_token(x) not in EXCLUDE_TOKENS

def clean_label(text: str) -> str:
    """Remove underscores and clean whitespace for readable plot text."""
    if not isinstance(text, str):
        text = str(text)
    return " ".join(text.replace("_", " ").split())

def filtered_copy(df: pd.DataFrame, needed_cols):
    df2 = df.copy()
    missing = [c for c in needed_cols if c not in df2.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    df2[SENT_COL] = pd.to_numeric(df2[SENT_COL], errors="coerce")
    return df2

def build_pivot(df, row_col, col_col):
    d = df[[row_col, col_col, SENT_COL]].copy()
    d = d[d[SENT_COL].notna()]
    d = d[d[row_col].apply(keep_value)]
    d = d[d[col_col].apply(keep_value)]

    pv = pd.pivot_table(
        d,
        index=row_col,
        columns=col_col,
        values=SENT_COL,
        aggfunc="mean"
    )

    row_counts = d.groupby(row_col)[SENT_COL].size().sort_values(ascending=False)
    col_counts = d.groupby(col_col)[SENT_COL].size().sort_values(ascending=False)

    pv = pv.reindex(index=row_counts.index, columns=col_counts.index)
    return pv, d


def save_heatmap(pv, title, out_png=None, cmap="RdBu_r", vmin=-1, vmax=1, annot=False):
    """
    Publication-ready heatmap.
    - All underscores removed from labels
    - Helvetica (with fallbacks)
    - Clear, readable fonts and spacing
    - Abbreviated axis labels + full descriptions in a clean legend
    """
    # Clean original labels (remove _)
    original_cols = [clean_label(c) for c in pv.columns]
    original_rows = [clean_label(i) for i in pv.index]

    # Create short abbreviations (first word) and full descriptions
    col_abbrev = []
    col_full = []
    for label in original_cols:
        parts = label.split()
        if len(parts) > 1:
            col_abbrev.append(parts[0])
            col_full.append(" ".join(parts[1:]))
        else:
            col_abbrev.append(label)
            col_full.append("")

    row_abbrev = []
    row_full = []
    for label in original_rows:
        parts = label.split()
        if len(parts) > 1:
            row_abbrev.append(parts[0])
            row_full.append(" ".join(parts[1:]))
        else:
            row_abbrev.append(label)
            row_full.append("")

    # DataFrame with abbreviated (clean) labels
    pv_plot = pv.copy()
    pv_plot.columns = col_abbrev
    pv_plot.index = row_abbrev

    # Figure size – generous for paper readability
    n_cols = max(pv.shape[1], 1)
    n_rows = max(pv.shape[0], 1)
    fig_w = max(12, 0.9 * n_cols + 4)   # extra space for legend
    fig_h = max(7, 0.55 * n_rows + 1.5)

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)

    # Main heatmap
    ax = sns.heatmap(
        pv_plot,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        center=0,
        annot=annot,
        fmt=".2f" if annot else "",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={
            "shrink": 0.75,
            "label": "Mean sentiment",
            "pad": 0.02
        },
        xticklabels=True,
        yticklabels=True,
        square=False,
        robust=True
    )

    # Title and ticks
    ax.set_title(clean_label(title), fontsize=15, pad=18, fontweight="medium")
    ax.tick_params(axis="x", rotation=45, labelsize=11, pad=4)
    ax.tick_params(axis="y", rotation=0, labelsize=11, pad=4)

    # Make tick labels slightly bolder / clearer
    for label in ax.get_xticklabels():
        label.set_fontweight("medium")
    for label in ax.get_yticklabels():
        label.set_fontweight("medium")

    # Colorbar label
    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.set_label("Mean sentiment", fontsize=12, labelpad=10)
        cbar.ax.tick_params(labelsize=10)

    # ---------- Legend (full descriptions) ----------
    col_legend = [f"{abbr}  →  {full}" for abbr, full in zip(col_abbrev, col_full) if full]
    row_legend = [f"{abbr}  →  {full}" for abbr, full in zip(row_abbrev, row_full) if full]

    legend_entries = []
    if col_legend:
        legend_entries.append("Columns")
        legend_entries.extend(col_legend)
    if row_legend:
        if legend_entries:
            legend_entries.append("")          # blank line separator
        legend_entries.append("Rows")
        legend_entries.extend(row_legend)

    if legend_entries:
        # Position legend to the right of the colorbar
        legend_ax = fig.add_axes([0.88, 0.15, 0.20, 0.70])
        legend_ax.axis("off")

        legend_text = "\n".join(legend_entries)
        legend_ax.text(
            0.0, 1.0,
            legend_text,
            fontsize=10,
            va="top",
            ha="left",
            linespacing=1.45,
            family="sans-serif",
            bbox=dict(
                boxstyle="round,pad=0.7",
                facecolor="white",
                edgecolor="#cccccc",
                alpha=0.95,
                linewidth=0.8
            )
        )

    # Tight layout that leaves room for the legend
    plt.tight_layout(rect=[0.02, 0.02, 0.85, 0.96])

    if out_png is not None:
        plt.savefig(out_png, dpi=400, bbox_inches="tight", facecolor="white")
        print(f"Saved: {out_png}")

    plt.show()
    plt.close()


def add_counts_sheet(writer, name, d, row_col, col_col):
    ct = pd.pivot_table(
        d,
        index=row_col,
        columns=col_col,
        values=SENT_COL,
        aggfunc="size",
        fill_value=0
    )
    ct.to_excel(writer, sheet_name=name)


# ----------------------------
# Main
# ----------------------------
def main():
    df = pd.read_excel(find_data_path())
    df = filtered_copy(df, [SENT_COL, RA_COL, TERR_COL, CLIM_COL, ACC_COL])

    out_xlsx = script_dir() / "hm_outputs.xlsx"

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        # 1. Range anxiety × Terrain
        pv1, d1 = build_pivot(df, RA_COL, TERR_COL)
        pv1.to_excel(writer, sheet_name="RA_x_Terrain_mean")
        add_counts_sheet(writer, "RA_x_Terrain_count", d1, RA_COL, TERR_COL)
        save_heatmap(
            pv1,
            "Range anxiety type × Terrain",
            script_dir() / "hm_ra_x_terrain.png"
        )

        # 2. Range anxiety × Climate
        pv2, d2 = build_pivot(df, RA_COL, CLIM_COL)
        pv2.to_excel(writer, sheet_name="RA_x_Climate_mean")
        add_counts_sheet(writer, "RA_x_Climate_count", d2, RA_COL, CLIM_COL)
        save_heatmap(
            pv2,
            "Range anxiety type × Climate",
            script_dir() / "hm_ra_x_climate.png"
        )

        # 3. Range anxiety × Accuracy
        pv3, d3 = build_pivot(df, RA_COL, ACC_COL)
        pv3.to_excel(writer, sheet_name="RA_x_Accuracy_mean")
        add_counts_sheet(writer, "RA_x_Accuracy_count", d3, RA_COL, ACC_COL)
        save_heatmap(
            pv3,
            "Range anxiety type × App accuracy",
            script_dir() / "hm_ra_x_accuracy.png"
        )

    print("Done.")
    print("Heatmaps saved with cleaned labels and Helvetica font.")


if __name__ == "__main__":
    main()