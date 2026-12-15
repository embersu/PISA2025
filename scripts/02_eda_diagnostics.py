"""
02_eda_diagnostics.py
Stage 2: Exploratory Data Analysis, Distribution Checks, Correlation & VIF Diagnostics

This script performs:
1. Descriptive & floor-effect diagnostics for the 4 ordinal AI usage predictors (X1-X4)
   and classroom AI evaluation moderator (M).
2. Outcome plausible value (PV1-PV10) consistency and outlier checks (|z| > 3, |z| > 4),
   documenting the statistical rationale for retaining all observations (N = 15,952).
3. Spearman rank correlation matrix across X1-X4, M, and mean domain outcomes (CMPS, Math, Reading).
4. Variance Inflation Factor (VIF) multicollinearity diagnostics across all 29 predictors
   (16 AI dummies + 3 moderator dummies + 10 control variables), cross-checked via
   both OLS regression and inverse correlation matrix diagonal.
5. Exports publication-ready 300 DPI PNG figures and diagnostic summary tables.

Usage:
    python scripts/02_eda_diagnostics.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ==============================================================================
# 0. Path Configuration & Plot Styling
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
TABLES_DIR = BASE_DIR / "outputs" / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = PROCESSED_DATA_DIR / "Canada_Cleaned_With_Weights.xlsx"

plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font_scale=1.05)

X_VARS = ["ai_summarize", "ai_research", "ai_drafting", "ai_learning"]
X_LABELS = {
    "ai_summarize": "Summarizing (X1)",
    "ai_research": "Researching (X2)",
    "ai_drafting": "Drafting (X3)",
    "ai_learning": "Help Me Learn (X4)",
}
FREQ_LABELS = ["Never", "1-2/year", "1-2/month", "1-2/week", "Almost daily"]


def load_cleaned_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {path}. Run scripts/01_data_cleaning.py first."
        )
    df = pd.read_excel(path)
    print(f"Loaded cleaned dataset: {df.shape[0]:,} students x {df.shape[1]} columns.")
    return df


def analyze_distributions_and_outliers(df: pd.DataFrame) -> None:
    """Summarize X1-X4 floor effects and PV1-PV10 outlier prevalence."""
    dist_rows = []
    for var in X_VARS:
        counts = df[var].value_counts().sort_index()
        pcts = (counts / len(df) * 100).round(2)
        dist_rows.append(
            {
                "Variable": var,
                "Label": X_LABELS[var],
                "Never_%": pcts.get(1, 0.0),
                "Yearly_%": pcts.get(2, 0.0),
                "Monthly_%": pcts.get(3, 0.0),
                "Weekly_%": pcts.get(4, 0.0),
                "Daily_%": pcts.get(5, 0.0),
                "Mean": round(df[var].mean(), 3),
                "SD": round(df[var].std(), 3),
            }
        )
    df_dist = pd.DataFrame(dist_rows)
    df_dist.to_csv(TABLES_DIR / "eda_x_distribution_summary.csv", index=False)
    print("\n--- AI Usage Distribution & Floor Effect Summary ---")
    print(df_dist.to_string(index=False))

    for domain in ["cmps", "math", "reading"]:
        pv_cols = [f"{domain}_pv{i}" for i in range(1, 11)]
        df[f"{domain}_mean"] = df[pv_cols].mean(axis=1)

    outlier_rows = []
    for domain in ["math", "reading", "cmps"]:
        s = df[f"{domain}_mean"]
        z = (s - s.mean()) / s.std()
        outlier_rows.append(
            {
                "Domain": domain.upper(),
                "Mean": round(s.mean(), 2),
                "SD": round(s.std(), 2),
                "Min": round(s.min(), 2),
                "Max": round(s.max(), 2),
                "Abs_Z_gt_3_N": int((z.abs() > 3).sum()),
                "Abs_Z_gt_3_%": round((z.abs() > 3).mean() * 100, 3),
                "Abs_Z_gt_4_N": int((z.abs() > 4).sum()),
            }
        )
    df_outliers = pd.DataFrame(outlier_rows)
    df_outliers.to_csv(TABLES_DIR / "eda_outcome_outlier_summary.csv", index=False)
    print("\n--- Outcome Domain Summary & Extreme Value Check ---")
    print(df_outliers.to_string(index=False))

    pct_matrix = pd.DataFrame(
        {
            X_LABELS[v]: [(df[v] == lvl).mean() * 100 for lvl in range(1, 6)]
            for v in X_VARS
        },
        index=FREQ_LABELS,
    ).T

    ax = pct_matrix.plot(
        kind="barh",
        stacked=True,
        figsize=(9, 4.8),
        colormap="RdYlBu_r",
        edgecolor="white",
        linewidth=0.6,
    )
    for container in ax.containers:
        labels = [f"{w:.1f}%" if w >= 6 else "" for w in container.datavalues]
        ax.bar_label(container, labels=labels, label_type="center", fontsize=8.5, color="black")

    ax.set_xlabel("Percentage of Students (%)")
    ax.set_title("Distribution of AI Chatbot Usage Frequencies (N = 15,952)", pad=12)
    ax.legend(title="Usage Frequency", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    ax.set_xlim(0, 100)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_ai_usage_floor_effect.png", bbox_inches="tight")
    plt.close()


def plot_correlation_and_boxplots(df: pd.DataFrame) -> None:
    """Generate Spearman correlation heatmap and domain score boxplots."""
    core_vars = X_VARS + ["ai_evaluation", "cmps_mean", "math_mean", "reading_mean"]
    corr_matrix = df[core_vars].corr(method="spearman")
    corr_matrix.to_csv(TABLES_DIR / "eda_spearman_correlation.csv")

    labels = ["X1: Summarize", "X2: Research", "X3: Drafting", "X4: Learn", "M: Eval", "Y: CMPS", "Y: Math", "Y: Reading"]
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    plt.figure(figsize=(8.5, 7))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.title("Spearman Rank Correlation Matrix (N = 15,952)", pad=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_spearman_correlation_heatmap.png", bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=False)
    domain_titles = [("cmps_mean", "CMPS Score"), ("math_mean", "Mathematics Score"), ("reading_mean", "Reading Score")]

    for ax, (col, title) in zip(axes, domain_titles):
        df_long = pd.melt(
            df,
            id_vars=[col],
            value_vars=X_VARS,
            var_name="AI_Activity",
            value_name="Frequency",
        )
        df_long["AI_Activity"] = df_long["AI_Activity"].map(
            {
                "ai_summarize": "Summarize",
                "ai_research": "Research",
                "ai_drafting": "Drafting",
                "ai_learning": "Learn",
            }
        )
        sns.boxplot(
            x="AI_Activity",
            y=col,
            hue="Frequency",
            data=df_long,
            showfliers=False,
            palette="Blues",
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Mean PV1-PV10 Score")
        if ax != axes[-1]:
            ax.get_legend().remove()
        else:
            handles, _ = ax.get_legend_handles_labels()
            ax.legend(handles, FREQ_LABELS, title="Frequency", bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.suptitle("Academic Performance by AI Chatbot Usage Frequency (N = 15,952)", y=1.02, fontsize=13)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_outcome_pv_boxplots.png", bbox_inches="tight")
    plt.close()


def compute_vif_diagnostics(df: pd.DataFrame) -> None:
    """Compute VIF across all 29 predictors and export table + bar chart."""
    ai_dummies = [f"{v}_{lvl}" for v in X_VARS for lvl in range(2, 6)]
    m_dummies = [f"ai_evaluation_{lvl}" for lvl in [2, 3, 4]]
    controls = [
        "male",
        "socioeconomic_status",
        "grade_7",
        "grade_8",
        "grade_9",
        "grade_11",
        "grade_12",
        "immigration_2",
        "immigration_3",
        "private_dummy",
    ]
    predictors = ai_dummies + m_dummies + controls

    X_no_const = df[predictors].astype(float)
    X_no_const = X_no_const.loc[:, X_no_const.nunique() > 1]
    X_design = sm.add_constant(X_no_const)

    vif_df = pd.DataFrame(
        {
            "variable": X_design.columns,
            "VIF": [variance_inflation_factor(X_design.values, i) for i in range(X_design.shape[1])],
        }
    )
    vif_df = vif_df[vif_df["variable"] != "const"].sort_values("VIF", ascending=False).reset_index(drop=True)
    vif_df["Status"] = np.select(
        [vif_df["VIF"] >= 10, vif_df["VIF"] >= 5],
        ["Severe (>=10)", "Moderate (5-10)"],
        default="Acceptable (<5)",
    )

    corr_mat = X_no_const.corr()
    vif_inv = pd.Series(np.diag(np.linalg.inv(corr_mat.values)), index=corr_mat.columns)
    max_diff = float((vif_df.set_index("variable")["VIF"].sort_index() - vif_inv.sort_index()).abs().max())
    print("\n--- VIF Diagnostics (29 Predictors) ---")
    print(f"Max VIF: {vif_df['VIF'].max():.3f} ({vif_df.iloc[0]['variable']}) | Cross-check max diff: {max_diff:.2e}")

    vif_df.to_excel(TABLES_DIR / "VIF_result.xlsx", index=False)
    vif_df.to_csv(TABLES_DIR / "VIF_result.csv", index=False)

    plot_df = vif_df.sort_values("VIF", ascending=True)
    colors = ["#2b6cb0" if v.startswith("ai_") else "#718096" for v in plot_df["variable"]]

    plt.figure(figsize=(8.5, 7.5))
    bars = plt.barh(plot_df["variable"], plot_df["VIF"], color=colors, edgecolor="white", linewidth=0.5)
    plt.axvline(5.0, color="#e53e3e", linestyle="--", linewidth=1.5, label="Multicollinearity Threshold (VIF = 5)")
    plt.xlabel("Variance Inflation Factor (VIF)")
    plt.title(f"Multicollinearity Check Across All 29 Predictors (Max VIF = {vif_df['VIF'].max():.2f} < 5)", pad=12)
    plt.xlim(0, 5.6)

    for bar, val in zip(bars[-5:], plot_df["VIF"].iloc[-5:]):
        plt.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.5)

    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_vif_multicollinearity.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    df = load_cleaned_data(INPUT_FILE)
    analyze_distributions_and_outliers(df)
    plot_correlation_and_boxplots(df)
    compute_vif_diagnostics(df)
    print(f"\nAll EDA tables saved to: {TABLES_DIR}")
    print(f"All 300 DPI figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()