import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# =========================
# CONFIG
# =========================
DATA_FILE = "data.xlsx"
SENT_COL = "sentiment"

PAIRS = [
    ("range_anxiety_type", "terrain_category", "RA_type_x_Terrain"),
    ("range_anxiety_type", "climate_category", "RA_type_x_Climate"),
    ("accuracy_category", "range_anxiety_type", "Accuracy_x_RA_type"),
    ("app_accuracy_sentiment", "ra_type_sentiment", "AppAccSent_x_RASent"),
    ("usertype_category", "range_anxiety_type", "UserType_x_RA_type"),
]

EXCLUDE = {"", "nan", "none", "unclear", "(blank)", "not mentioned"}

# =========================
# COLOR MAP (YOUR PALETTE)
# =========================
COLORS = [
    (120/255, 200/255, 65/255),   # #78C841
    (180/255, 229/255, 13/255),   # #B4E50D
    (255/255, 155/255, 47/255),   # #FF9B2F
    (251/255, 65/255, 65/255)     # #FB4141
]

RA_CMAP = LinearSegmentedColormap.from_list(
    "ra_palette",
    COLORS,
    N=256
)

# =========================
# GLOBAL FONT SETTINGS (Helvetica preferred)
# =========================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans", "sans-serif"],
    "font.size": 23,
    "axes.titlesize": 16,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.titlesize": 16,
})

# =========================
# HELPERS
# =========================
def here():
    return Path(__file__).resolve().parent

def clean_token(x):
    if pd.isna(x):
        return ""
    return str(x).strip().lower()

def keep(x):
    return clean_token(x) not in EXCLUDE

def clean_label(text) -> str:
    """Remove underscores and clean whitespace for readable plot text."""
    if not isinstance(text, str):
        text = str(text)
    return " ".join(text.replace("_", " ").split())

def load_data():
    path = here() / DATA_FILE
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_excel(path)
    df[SENT_COL] = pd.to_numeric(df[SENT_COL], errors="coerce")
    return df

def build_tables(df, r, c):
    d = df[[r, c, SENT_COL]].copy()
    d = d[d[SENT_COL].notna()]
    d = d[d[r].apply(keep)]
    d = d[d[c].apply(keep)]

    mean_pv = pd.pivot_table(
        d, index=r, columns=c, values=SENT_COL, aggfunc="mean"
    )

    count_pv = pd.pivot_table(
        d, index=r, columns=c, values=SENT_COL, aggfunc="size", fill_value=0
    )

    r_order = d.groupby(r)[SENT_COL].size().sort_values(ascending=False).index
    c_order = d.groupby(c)[SENT_COL].size().sort_values(ascending=False).index

    mean_pv = mean_pv.reindex(index=r_order, columns=c_order)
    count_pv = count_pv.reindex(index=r_order, columns=c_order)

    return mean_pv, count_pv


def plot_heatmap(pv, title, fname=None, cmap="RdBu_r", vmin=None, vmax=None, annot=False):
    """
    Publication-ready heatmap.
    - All underscores removed
    - Helvetica font
    - Clear abbreviated axis labels + full descriptions in a clean legend
    """
    # Clean original labels (remove all underscores)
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
    is_sentiment = (vmin == -1 and vmax == 1)
    ax = sns.heatmap(
        pv_plot,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        center=0 if is_sentiment else None,
        annot=annot,
        fmt=".2f" if annot else "",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={
            "shrink": 0.75,
            "label": "Mean sentiment" if is_sentiment else "Count",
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

    # Slightly bolder tick labels
    for label in ax.get_xticklabels():
        label.set_fontweight("medium")
    for label in ax.get_yticklabels():
        label.set_fontweight("medium")

    # Colorbar label
    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.set_label(
            "Mean sentiment" if is_sentiment else "Count",
            fontsize=12,
            labelpad=10
        )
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

    if fname is not None:
        plt.savefig(fname, dpi=400, bbox_inches="tight", facecolor="white")
        print(f"Saved: {fname}")

    plt.show()
    plt.close()


# =========================
# MAIN
# =========================
def main():
    df = load_data()
    out_xlsx = here() / "heatmap_tables.xlsx"

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        for r, c, tag in PAIRS:
            mean_pv, count_pv = build_tables(df, r, c)

            mean_pv.to_excel(writer, sheet_name=f"{tag}_mean")
            count_pv.to_excel(writer, sheet_name=f"{tag}_count")

            # Mean sentiment heatmap
            plot_heatmap(
                mean_pv,
                f"{tag} (mean sentiment)",
                here() / f"{tag}_mean.png",
                cmap="RdBu_r",
                vmin=-1,
                vmax=1
            )

            # Count heatmap
            plot_heatmap(
                count_pv,
                f"{tag} (count)",
                here() / f"{tag}_count.png",
                cmap="rocket"
            )

    print("All heatmaps generated.")
    print("PNG files + heatmap_tables.xlsx created.")


if __name__ == "__main__":
    main()