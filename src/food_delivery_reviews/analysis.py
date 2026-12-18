"""Analyze the model-labeled corpus: apps compared, trends over time, app versions.

Usage (from the repo root, after `uv run predict`):

    uv run analyze

Writes tables to results/analysis/*.csv and figures to results/figures/*.png
(for the report). The dashboard uses the same functions.

Note on time coverage: Google Play only serves recent reviews, so DoorDash and
Uber Eats are covered from late October 2026, Grubhub (fewer reviews per day)
from August 2025. Trend comparisons across apps therefore use the common window.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from food_delivery_reviews.labels import LABELS

PREDICTIONS = Path("data/processed/predictions.csv")
TABLE_DIR = Path("results/analysis")
FIG_DIR = Path("results/figures")

APP_NAMES = {"doordash": "DoorDash", "ubereats": "Uber Eats", "grubhub": "Grubhub"}
# fixed color per app (validated categorical slots 1-3, light mode); never re-assigned by rank
APP_COLORS = {"doordash": "#257de0", "ubereats": "#f47230", "grubhub": "#00b894"}
LABEL_NAMES = {
    "delivery": "Delivery",
    "order_accuracy": "Order accuracy",
    "food_quality": "Food quality",
    "fees_pricing": "Fees & pricing",
    "customer_service": "Customer service",
    "app_issues": "App issues",
}


def load(path: Path = PREDICTIONS) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df["any_complaint"] = df[LABELS].max(axis=1)
    return df


def common_window(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the dates every app covers."""
    start = df.groupby("app")["date"].min().max()
    return df[df["date"] >= start]


def complaint_share(df: pd.DataFrame) -> pd.DataFrame:
    """Share of each app's reviews that raise each complaint (rows: app, cols: categories)."""
    out = df.groupby("app")[[*LABELS, "any_complaint"]].mean()
    out["n_reviews"] = df.groupby("app").size()
    return out


def mix_among_complaints(df: pd.DataFrame) -> pd.DataFrame:
    """Of all complaint mentions per app, what fraction is each category (rows sum to 1)."""
    counts = df.groupby("app")[LABELS].sum()
    return counts.div(counts.sum(axis=1), axis=0)


def weekly_trend(df: pd.DataFrame, min_reviews: int = 20) -> pd.DataFrame:
    """Long table: app, week, category, share of that week's reviews; weeks with few reviews dropped."""
    df = df.assign(week=df["date"].dt.to_period("W").dt.start_time)
    df = df[df["week"] >= df["date"].min().normalize()]  # drop the first, partial week
    g = df.groupby(["app", "week"])
    share = g[LABELS].mean()
    share["n"] = g.size()
    share = share[share["n"] >= min_reviews].reset_index()
    return share.melt(
        id_vars=["app", "week", "n"], value_vars=LABELS, var_name="category", value_name="share"
    )


def version_key(v) -> tuple:
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        return (math.inf,)


def version_rates(df: pd.DataFrame, min_reviews: int = 40) -> pd.DataFrame:
    """Complaint rates per app version, with a z-score against the app's overall rate.

    z > 2 means the version has clearly more of that complaint than usual for the app
    (binomial standard error), i.e. a candidate "spike after a release".
    """
    df = df.dropna(subset=["app_version"])
    rows = []
    for app, part in df.groupby("app"):
        base = part[LABELS].mean()
        for version, v in part.groupby("app_version"):
            if len(v) < min_reviews:
                continue
            row = {"app": app, "app_version": version, "n": len(v), "first_seen": v["date"].min().date()}
            for lab in LABELS:
                p0 = base[lab]
                se = math.sqrt(p0 * (1 - p0) / len(v)) or np.nan
                row[lab] = v[lab].mean()
                row[f"{lab}_z"] = (v[lab].mean() - p0) / se
            rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["_key"] = out["app_version"].map(version_key)
    return out.sort_values(["app", "_key"]).drop(columns="_key").reset_index(drop=True)


def spikes(versions: pd.DataFrame, z: float = 2.0) -> pd.DataFrame:
    """Long table of (app, version, category) where the complaint rate is unusually high."""
    rows = []
    for _, r in versions.iterrows():
        for lab in LABELS:
            if r[f"{lab}_z"] >= z:
                rows.append(
                    {
                        "app": r["app"],
                        "app_version": r["app_version"],
                        "n": r["n"],
                        "category": lab,
                        "rate": r[lab],
                        "z": r[f"{lab}_z"],
                    }
                )
    return pd.DataFrame(rows).sort_values("z", ascending=False) if rows else pd.DataFrame()


# ---------- static figures for the report ----------


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#444444")
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_app_share(share: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    apps = [a for a in APP_NAMES if a in share.index]
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    y = np.arange(len(LABELS))
    h = 0.8 / len(apps)
    for i, app in enumerate(apps):
        vals = share.loc[app, LABELS].values * 100
        pos = y - 0.4 + h * (i + 0.5)
        ax.barh(pos, vals, height=h * 0.85, color=APP_COLORS[app], label=APP_NAMES[app])
        for p, v in zip(pos, vals):
            ax.text(v + 0.4, p, f"{v:.0f}%", va="center", fontsize=7, color="#444444")
    ax.set_yticks(y, [LABEL_NAMES[lab] for lab in LABELS])
    ax.invert_yaxis()
    ax.set_xlabel("% of reviews raising the complaint")
    ax.set_title("Complaint categories by app", loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_weekly_trend(trend: pd.DataFrame, path: Path) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), dpi=200, sharex=True, sharey=True)
    for ax, lab in zip(axes.flat, LABELS):
        part = trend[trend["category"] == lab]
        for app, name in APP_NAMES.items():
            s = part[part["app"] == app]
            if not s.empty:
                ax.plot(s["week"], s["share"] * 100, color=APP_COLORS[app], linewidth=2, label=name)
        ax.set_title(LABEL_NAMES[lab], loc="left", fontsize=9)
        _style(ax)
        ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.tick_params(axis="x", labelsize=7)
    axes[0, 0].set_ylabel("% of reviews")
    axes[1, 0].set_ylabel("% of reviews")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False)
    fig.suptitle("Weekly complaint share (common date window)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    df = load()
    model = df["model"].iloc[0]
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    share = complaint_share(df)
    share.round(4).to_csv(TABLE_DIR / "complaint_share_by_app.csv")
    share_neg = complaint_share(df[df["stars"] <= 2])
    share_neg.round(4).to_csv(TABLE_DIR / "complaint_share_by_app_1_2_stars.csv")
    mix_among_complaints(df).round(4).to_csv(TABLE_DIR / "complaint_mix_by_app.csv")

    recent = common_window(df)
    trend = weekly_trend(recent)
    trend.to_csv(TABLE_DIR / "weekly_trend.csv", index=False)

    versions = version_rates(df)
    versions.round(4).to_csv(TABLE_DIR / "version_rates.csv", index=False)
    sp = spikes(versions)
    sp.round(4).to_csv(TABLE_DIR / "version_spikes.csv", index=False)

    fig_app_share(share, FIG_DIR / "complaint_share_by_app.png")
    fig_weekly_trend(trend, FIG_DIR / "weekly_trend.png")

    print(f"Model: {model}")
    print("\n% of reviews raising each complaint:")
    print((share[LABELS + ["any_complaint"]] * 100).round(1).to_string())
    print("\nTop version spikes (z >= 2):")
    print(sp.head(10).round(3).to_string(index=False) if not sp.empty else "none")
    print(f"\nTables in {TABLE_DIR}/, figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
