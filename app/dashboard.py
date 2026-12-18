"""Streamlit dashboard: classify a review live and explore the results.

Run from the repo root:

    uv run streamlit run app/dashboard.py

Uses the best trained model in models/ (DistilBERT v2 > DistilBERT > TF-IDF) and
the corpus predictions in data/processed/predictions.csv. On a fresh checkout
(no models/, no predictions) it trains the TF-IDF baseline and labels the corpus
itself, which takes a few seconds.
"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from food_delivery_reviews import analysis
from food_delivery_reviews.labels import CATEGORIES, LABELS
from food_delivery_reviews.predict import PREDICTIONS, Classifier, default_model_path, label_corpus

st.set_page_config(page_title="Why do users complain?", layout="wide")

APP_SCALE = alt.Scale(
    domain=list(analysis.APP_NAMES.values()), range=[analysis.APP_COLORS[a] for a in analysis.APP_NAMES]
)
MODEL_COLORS = {"tfidf_logreg": "#6a4ce2", "distilbert-base-uncased": "#008a17"}
CAT_ORDER = [analysis.LABEL_NAMES[lab] for lab in LABELS]


@st.cache_resource
def get_classifier() -> Classifier:
    return Classifier(default_model_path(train_if_missing=True))


@st.cache_data
def get_predictions() -> pd.DataFrame:
    if not PREDICTIONS.exists():
        with st.spinner("First run: labeling all reviews with the current model ..."):
            label_corpus(get_classifier())
    df = analysis.load(PREDICTIONS)
    df["App"] = df["app"].map(analysis.APP_NAMES)
    return df


def long_share(df: pd.DataFrame) -> pd.DataFrame:
    share = analysis.complaint_share(df)[LABELS].reset_index()
    out = share.melt(id_vars="app", var_name="category", value_name="share")
    out["App"] = out["app"].map(analysis.APP_NAMES)
    out["Category"] = out["category"].map(analysis.LABEL_NAMES)
    out["Percent"] = (out["share"] * 100).round(1)
    return out


st.title("Why do users complain?")
st.caption(
    "Complaint reasons in Google Play reviews of DoorDash, Uber Eats and Grubhub, "
    "classified into six categories by a model trained on LLM-labeled reviews."
)

tab_live, tab_apps, tab_trend, tab_version, tab_models = st.tabs(
    ["Classify a review", "Compare apps", "Trends", "App versions", "Model results"]
)

# ---------- 1. live classification ----------
with tab_live:
    clf = get_classifier()
    if clf is not None:
        st.write(f"Model: `{clf.name}`")
        text = st.text_area(
            "Paste or write a review",
            "Waited over an hour, the fries were cold and support only offered a $2 credit.",
            height=110,
        )
        if text.strip():
            probs = clf.predict_proba([text])[0]
            res = pd.DataFrame(
                {
                    "Category": CAT_ORDER,
                    "Probability": probs.round(3),
                    "Threshold": clf.thresholds.round(2),
                    "Predicted": probs >= clf.thresholds,
                    "Definition": [CATEGORIES[lab] for lab in LABELS],
                }
            )
            picked = res.loc[res["Predicted"], "Category"].tolist()
            st.subheader("Complaints found: " + (", ".join(picked) if picked else "none"))
            bars = (
                alt.Chart(res)
                .mark_bar(cornerRadiusEnd=4, height=18)
                .encode(
                    x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("Category:N", sort=CAT_ORDER, title=None),
                    color=alt.condition("datum.Predicted", alt.value("#257de0"), alt.value("#c8c8c8")),
                    tooltip=["Category", "Probability", "Threshold", "Definition"],
                )
            )
            ticks = (
                alt.Chart(res)
                .mark_tick(color="#191919", thickness=2, size=22)
                .encode(x="Threshold:Q", y=alt.Y("Category:N", sort=CAT_ORDER))
            )
            st.altair_chart((bars + ticks).properties(height=260), use_container_width=True)
            st.caption("Blue = predicted. Black tick = the category's decision threshold.")

# ---------- data for the other tabs ----------
df = get_predictions()
st.sidebar.write(f"Corpus labeled by `{df['model'].iloc[0]}`")

# ---------- 2. compare apps ----------
if df is not None:
    with tab_apps:
        c1, c2 = st.columns(2)
        stars = c1.slider("Star rating", 1, 5, (1, 5))
        dmin, dmax = df["date"].min().date(), df["date"].max().date()
        window_start = analysis.common_window(df)["date"].min().date()
        dates = c2.date_input("Date range", (window_start, dmax), min_value=dmin, max_value=dmax)
        sel = df[df["stars"].between(*stars)]
        if isinstance(dates, tuple) and len(dates) == 2:
            sel = sel[(sel["date"].dt.date >= dates[0]) & (sel["date"].dt.date <= dates[1])]
        counts = sel.groupby("App").size()
        st.write(" · ".join(f"**{a}**: {counts.get(a, 0):,} reviews" for a in analysis.APP_NAMES.values()))
        if len(sel):
            data = long_share(sel)
            chart = (
                alt.Chart(data)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    y=alt.Y("Category:N", sort=CAT_ORDER, title=None),
                    yOffset=alt.YOffset("App:N", sort=list(analysis.APP_NAMES.values())),
                    x=alt.X("Percent:Q", title="% of reviews raising the complaint"),
                    color=alt.Color("App:N", scale=APP_SCALE, legend=alt.Legend(orient="top", title=None)),
                    tooltip=["App", "Category", alt.Tooltip("Percent:Q", format=".1f")],
                )
                .properties(height=430)
            )
            st.altair_chart(chart, use_container_width=True)
            with st.expander("Table"):
                st.dataframe(data.pivot(index="Category", columns="App", values="Percent").loc[CAT_ORDER])
            st.caption(
                "Default date range = the window all three apps cover "
                "(Google Play only serves recent reviews, so DoorDash and Uber Eats start in late October)."
            )

    # ---------- 3. trends ----------
    with tab_trend:
        lab_name = st.selectbox("Category", CAT_ORDER, key="trend_cat")
        lab = LABELS[CAT_ORDER.index(lab_name)]
        trend = analysis.weekly_trend(analysis.common_window(df))
        part = trend[trend["category"] == lab].assign(
            App=lambda d: d["app"].map(analysis.APP_NAMES), Percent=lambda d: (d["share"] * 100).round(1)
        )
        hover = alt.selection_point(fields=["week"], nearest=True, on="pointerover", empty=False)
        base = alt.Chart(part).encode(
            x=alt.X("week:T", title="Week"),
            y=alt.Y("Percent:Q", title="% of reviews"),
            color=alt.Color("App:N", scale=APP_SCALE, legend=alt.Legend(orient="top", title=None)),
        )
        lines = base.mark_line(strokeWidth=2)
        points = base.mark_point(size=60, filled=True).encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[
                "App",
                alt.Tooltip("week:T", title="Week of"),
                "Percent",
                alt.Tooltip("n:Q", title="Reviews"),
            ],
        )
        rule = (
            alt.Chart(part)
            .mark_rule(color="#999999")
            .encode(x="week:T", opacity=alt.condition(hover, alt.value(0.6), alt.value(0)))
            .add_params(hover)
        )
        st.altair_chart((lines + points + rule).properties(height=380), use_container_width=True)
        st.caption("Weeks with fewer than 20 reviews for an app are left out.")

    # ---------- 4. app versions ----------
    with tab_version:
        c1, c2, c3 = st.columns(3)
        app_name = c1.selectbox("App", list(analysis.APP_NAMES.values()))
        app = {v: k for k, v in analysis.APP_NAMES.items()}[app_name]
        lab_name = c2.selectbox("Category", CAT_ORDER, index=CAT_ORDER.index("App issues"), key="ver_cat")
        lab = LABELS[CAT_ORDER.index(lab_name)]
        min_n = c3.number_input("Min. reviews per version", 10, 200, 40, step=10)
        versions = analysis.version_rates(df, min_reviews=int(min_n))
        v = versions[versions["app"] == app].copy()
        if v.empty:
            st.info("No version has enough reviews.")
        else:
            v["Percent"] = (v[lab] * 100).round(1)
            v["z"] = v[f"{lab}_z"].round(1)
            v["Spike"] = v["z"] >= 2
            base_rate = df.loc[df["app"] == app, lab].mean() * 100
            bars = (
                alt.Chart(v)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("app_version:N", sort=None, title="App version (oldest → newest)"),
                    y=alt.Y("Percent:Q", title=f"% of reviews: {lab_name}"),
                    color=alt.condition(
                        "datum.Spike", alt.value(analysis.APP_COLORS[app]), alt.value("#c8c8c8")
                    ),
                    tooltip=["app_version", "first_seen", "n", "Percent", "z"],
                )
            )
            avg = alt.Chart(pd.DataFrame({"y": [base_rate]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
            st.altair_chart((bars + avg).properties(height=360), use_container_width=True)
            st.caption(
                f"Colored = spike (z ≥ 2 vs. the app's average of {base_rate:.1f}%, dashed line). "
                "Many versions are tested, so expect a few false spikes."
            )

# ---------- 5. model results ----------
with tab_models:
    summary = Path("results/summary.csv")
    if not summary.exists():
        st.info(
            "Run `uv run experiments` (or `uv run experiments --only-summary`) to build the results table."
        )
    else:
        table = pd.read_csv(summary)
        st.dataframe(table, hide_index=True)
        curve = table[table["model"].isin(MODEL_COLORS) & ~table["run"].str.contains("frozen")]
        chart = (
            alt.Chart(curve)
            .mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2)
            .encode(
                x=alt.X("train_size:Q", title="Training reviews"),
                y=alt.Y("val_macro_f1:Q", title="Validation macro-F1", scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "model:N",
                    scale=alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["run", "train_size", "val_macro_f1"],
            )
            .properties(height=320, title="Learning curve")
        )
        st.altair_chart(chart, use_container_width=True)
        per_class = []
        for path in sorted(Path("results").glob("*.json")):
            r = json.loads(path.read_text())
            split = "gold" if "gold" in r else "val"
            if "_n" in path.stem or split not in r:
                continue
            for lab, m in r[split]["per_class"].items():
                per_class.append({"run": path.stem, "split": split, "category": lab, "F1": round(m["f1"], 3)})
        if per_class:
            st.write("Per-class F1 (gold set when available, otherwise validation):")
            st.dataframe(pd.DataFrame(per_class).pivot(index="category", columns="run", values="F1"))
