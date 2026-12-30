"""Does anything in this food delivery dataset explain why customers go inactive?

Run: python analysis.py
Needs Foodpanda_raw.csv in this folder (see the README for the source).
Prints the results and saves the charts in images/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal, mannwhitneyu
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
DATES = ["signup_date", "order_date", "last_order_date", "rating_date"]
CATEGORIES = ["gender", "age", "city", "restaurant_name", "dish_name", "category",
              "payment_method", "delivery_status"]
NUMBERS = ["order_frequency", "loyalty_points", "price", "quantity", "revenue", "rating", "days_since_last_order"]
TIERS = ["Low", "Medium", "High", "Very High"]
BLUE, GREY, INK = "#2a78d6", "#8a8a85", "#2b2b29"


def load(path=HERE / "Foodpanda_raw.csv"):
    """Read the raw file, fix the types and add the derived columns."""
    df = pd.read_csv(path)
    for column in DATES:
        df[column] = pd.to_datetime(df[column], format="%m/%d/%Y")
    df["inactive"] = df["churned"] == "Inactive"
    df["revenue"] = df["price"] * df["quantity"]
    df["days_since_last_order"] = (df["last_order_date"].max() - df["last_order_date"]).dt.days
    df["frequency_tier"] = pd.qcut(df["order_frequency"], 4, labels=TIERS)
    df["loyalty_tier"] = pd.qcut(df["loyalty_points"], 4, labels=TIERS)
    return df


def impossible_records(df):
    """Share of rows that wouldn't make sense on a real platform."""
    return pd.Series({
        "Order placed before the customer signed up": (df["order_date"] < df["signup_date"]).mean(),
        "Rating given before the order": (df["rating_date"] < df["order_date"]).mean(),
        "'Last order' is earlier than this order": (df["last_order_date"] < df["order_date"]).mean(),
        "Burger, fries, pizza or sandwich listed as dessert":
            (df["category"].eq("Dessert") & df["dish_name"].isin(["Burger", "Fries", "Pizza", "Sandwich"])).mean(),
    })


def churn_tests(df):
    """One test per column: does it differ between active and inactive customers?

    A p-value under 0.05 would hint at a real difference.
    """
    p_values = {}
    for column in CATEGORIES + ["frequency_tier", "loyalty_tier"]:
        p_values[column] = chi2_contingency(pd.crosstab(df[column], df["inactive"]))[1]
    segments = df["frequency_tier"].astype(str) + " / " + df["loyalty_tier"].astype(str)
    p_values["frequency x loyalty (16 groups)"] = chi2_contingency(pd.crosstab(segments, df["inactive"]))[1]
    for column in NUMBERS:
        groups = df.loc[df["inactive"], column], df.loc[~df["inactive"], column]
        p_values[column] = mannwhitneyu(*groups)[1]
    return pd.Series(p_values).sort_values()


def model_scores(df):
    """Cross-validated ROC AUC. 0.5 is a coin flip and 1.0 is perfect."""
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    models = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(300, min_samples_leaf=5, random_state=42, n_jobs=-1),
    }
    scores = {}
    for name, model in models.items():
        prepare = make_column_transformer((StandardScaler(), NUMBERS), (OneHotEncoder(), CATEGORIES))
        scores[name] = cross_val_score(make_pipeline(prepare, model), df[NUMBERS + CATEGORIES], df["inactive"],
                                       cv=folds, scoring="roc_auc").mean()
    return pd.Series(scores)


def style(ax, title, subtitle):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#d5d5d0")
    ax.tick_params(length=0, colors=INK)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=30)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color="#5c5c58", va="bottom")


def plot_segments(df):
    """Inactive share for each group, with 95% confidence intervals."""
    groups = {"Order frequency": "frequency_tier", "Loyalty points": "loyalty_tier",
              "Delivery": "delivery_status", "Rating": "rating"}
    rows = []
    for title, column in groups.items():
        for value, inactive in df.groupby(column, observed=True)["inactive"]:
            share = inactive.mean()
            rows.append((f"{title}: {value}", share, 1.96 * np.sqrt(share * (1 - share) / len(inactive))))
    labels, shares, errors = zip(*rows[::-1])
    overall = df["inactive"].mean()

    fig, ax = plt.subplots(figsize=(9, 6.6))
    ax.axvline(100 * overall, color=GREY, linewidth=1.5, linestyle="--")
    ax.errorbar(100 * np.array(shares), range(len(rows)), xerr=100 * np.array(errors), fmt="o",
                color=BLUE, markersize=8, elinewidth=2)
    ax.set_yticks(range(len(rows)), labels)
    ax.set_xlim(40, 60)
    ax.set_xlabel("Inactive customers (%)", color=INK)
    ax.text(100 * overall + 0.2, len(rows) - 0.45, f"Average {overall:.1%}", color="#5c5c58", fontsize=9)
    style(ax, "Every group churns at about the same rate",
          "Share of inactive customers, with 95% confidence intervals. The axis runs from 40% to 60%.")
    fig.savefig(HERE / "images" / "churn_by_segment.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_impossible(checks):
    checks = checks.sort_values()
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.barh(checks.index, 100 * checks, color=BLUE, height=0.5)
    for i, value in enumerate(checks):
        ax.text(100 * value + 0.8, i, f"{value:.0%}", va="center", color=INK)
    ax.set_xlim(0, 60)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    style(ax, "Many records don't make sense", "Share of the 6,000 rows that fail each check")
    ax.spines["bottom"].set_visible(False)
    fig.savefig(HERE / "images" / "impossible_records.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load()
    (HERE / "images").mkdir(exist_ok=True)
    checks = impossible_records(df)
    revenue = df.groupby("frequency_tier", observed=True)["revenue"].sum()
    ratings = [group["rating"] for _, group in df.groupby("delivery_status")]

    print(f"{len(df):,} rows, {df['customer_id'].nunique():,} customers, {df.isna().sum().sum()} missing values")
    print(f"Inactive customers: {df['inactive'].mean():.1%}\n")
    print("Records that make no sense\n" + checks.map("{:.1%}".format).to_string() + "\n")
    print("Link with churn (p-values)\n" + churn_tests(df).map("{:.3f}".format).to_string() + "\n")
    print(f"Do ratings differ by delivery outcome? p = {kruskal(*ratings)[1]:.3f}\n")
    print("Revenue share by order frequency\n" + (revenue / revenue.sum()).map("{:.1%}".format).to_string() + "\n")
    print("Predicting churn (ROC AUC)\n" + model_scores(df).map("{:.3f}".format).to_string())
    plot_segments(df)
    plot_impossible(checks)


if __name__ == "__main__":
    main()
