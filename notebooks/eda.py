"""
notebooks/eda.py
────────────────
Exploratory Data Analysis — run as a script or open as a Jupyter notebook.
Generates plots saved to notebooks/plots/.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_preprocessing import load_and_preprocess, get_state_df, list_states

PLOTS_DIR = Path(__file__).parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# ── Load data ────────────────────────────────────────────────────────────────
print("Loading data …")
df = load_and_preprocess(save=False)
states = list_states(df)
print(f"States: {len(states)}  |  Rows: {len(df)}")
print(df.head())

# ── 1. Overall weekly sales trend (top-5 states by total sales) ──────────────
top5 = (
    df.groupby("State")["sales"].sum()
    .nlargest(5)
    .index.tolist()
)

fig, ax = plt.subplots(figsize=(14, 6))
for state in top5:
    sdf = get_state_df(df, state)
    ax.plot(sdf["Date"], sdf["sales"] / 1e6, label=state, linewidth=1.5)

ax.set_title("Weekly Sales – Top 5 States", fontsize=14)
ax.set_ylabel("Sales ($ Millions)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=45)
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "top5_states_trend.png", dpi=150)
plt.close()
print("✅ Saved top5_states_trend.png")

# ── 2. Monthly seasonality (aggregated across all states) ────────────────────
df["Month"] = df["Date"].dt.month
monthly = df.groupby("Month")["sales"].mean() / 1e6

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(monthly.index, monthly.values, color="steelblue")
ax.set_title("Average Weekly Sales by Month (All States)")
ax.set_xlabel("Month")
ax.set_ylabel("Avg Sales ($ Millions)")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                     "Jul","Aug","Sep","Oct","Nov","Dec"])
plt.tight_layout()
plt.savefig(PLOTS_DIR / "monthly_seasonality.png", dpi=150)
plt.close()
print("✅ Saved monthly_seasonality.png")

# ── 3. Sales distribution per state (box-plot, top-15) ──────────────────────
top15 = (
    df.groupby("State")["sales"].sum()
    .nlargest(15)
    .index.tolist()
)
subset = df[df["State"].isin(top15)]
grouped = [subset[subset["State"] == s]["sales"].values / 1e6 for s in top15]

fig, ax = plt.subplots(figsize=(16, 6))
ax.boxplot(grouped, labels=top15, vert=True, patch_artist=True)
ax.set_title("Sales Distribution – Top 15 States")
ax.set_ylabel("Weekly Sales ($ Millions)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "sales_distribution_boxplot.png", dpi=150)
plt.close()
print("✅ Saved sales_distribution_boxplot.png")

# ── 4. Lag correlations for a sample state ───────────────────────────────────
sample = get_state_df(df, "California")
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, lag in zip(axes, [1, 4, 8]):
    col = f"lag_{lag}"
    if col in sample.columns:
        ax.scatter(sample[col] / 1e6, sample["sales"] / 1e6, alpha=0.4, s=10)
        ax.set_xlabel(f"Lag {lag} weeks ($ M)")
        ax.set_ylabel("Sales ($ M)")
        ax.set_title(f"California – lag_{lag} correlation")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "california_lag_correlations.png", dpi=150)
plt.close()
print("✅ Saved california_lag_correlations.png")

print("\nEDA complete. Plots saved in:", PLOTS_DIR)
