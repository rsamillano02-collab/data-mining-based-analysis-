"""
app.py - Data Mining-Based Analysis of Flood Vulnerability, Fertilizer Usage,
and Rice Yield Prediction in Bunawan, Agusan del Sur  (Streamlit + Plotly)

Run:  streamlit run app.py
"""
import io
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from generate_data import generate_synthetic_data

st.set_page_config(page_title="Bunawan Rice Decision Support", page_icon="🌾", layout="wide")

# ----------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------
DATA_FILE = Path(__file__).with_name("bunawan_rice_data.csv")
REQUIRED = ["barangay", "season_year", "flood_exposure_level", "flooded_area_ha",
            "fertilizer_type", "fertilizer_kg_per_ha", "planted_area_ha",
            "rainfall_mm", "yield_tons_per_ha"]
NUM_COLS = ["flooded_area_ha", "fertilizer_kg_per_ha", "planted_area_ha",
            "rainfall_mm", "yield_tons_per_ha"]
CAT_COLS = ["barangay", "season_year", "flood_exposure_level", "fertilizer_type"]
LEVELS = ["Low", "Medium", "High"]
FLOOD_COLORS = {"Low": "#2e9e5b", "Medium": "#f0a202", "High": "#d1495b"}
YIELD_COLORS = {"Low": "#d1495b", "Medium": "#f0a202", "High": "#2e9e5b"}

# Model features (the target yield_tons_per_ha is NOT used, to avoid leakage)
F_NUM = ["flooded_area_ha", "fertilizer_kg_per_ha", "planted_area_ha", "rainfall_mm", "flooded_ratio"]
F_ORD = ["flood_exposure_level"]
F_CAT = ["barangay", "fertilizer_type", "season"]
FEATURES = F_NUM + F_ORD + F_CAT

# Barangay-level features used by K-Means
CL_FEATS = ["avg_flooded_ratio", "pct_high_flood", "avg_rain", "avg_fert", "avg_yield", "yield_std"]

# Priority score weights (documented in the Decision Support tab)
W_FLOOD, W_YIELD, W_VAR = 0.4, 0.4, 0.2


# ----------------------------------------------------------------------------
# SMALL UI HELPERS (work across Streamlit versions)
# ----------------------------------------------------------------------------
def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def table(df: pd.DataFrame):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


def df_to_md(df: pd.DataFrame) -> str:
    """Tiny markdown-table writer (avoids the 'tabulate' dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# DATA LOADING & PREPROCESSING
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(file_bytes: Optional[bytes]) -> pd.DataFrame:
    """Uploaded CSV > local CSV > freshly generated synthetic data."""
    if file_bytes is not None:
        return pd.read_csv(io.BytesIO(file_bytes))
    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE)
    return generate_synthetic_data()


def missing_report(raw: pd.DataFrame) -> pd.DataFrame:
    m = raw.isna().sum().rename("missing").to_frame()
    m["percent"] = (m["missing"] / len(raw) * 100).round(2)
    return m.reset_index().rename(columns={"index": "column"})


@st.cache_data(show_spinner=False)
def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean types, impute missing values, derive features, create yield_level."""
    df = raw.copy()
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CAT_COLS:
        df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan, "": np.nan})
    df["flood_exposure_level"] = df["flood_exposure_level"].str.title()

    # Rows without a yield cannot be labelled/modelled -> drop (never impute the target)
    df = df.dropna(subset=["yield_tons_per_ha"]).copy()

    # Categorical -> mode ; numeric -> median of the same barangay, then overall median
    df["barangay"] = df["barangay"].fillna("Unknown")
    for c in ["season_year", "flood_exposure_level", "fertilizer_type"]:
        df[c] = df[c].fillna(df[c].mode().iloc[0])
    for c in [x for x in NUM_COLS if x != "yield_tons_per_ha"]:
        df[c] = df[c].fillna(df.groupby("barangay")[c].transform("median")).fillna(df[c].median())

    # Derived features
    df["flooded_ratio"] = (df["flooded_area_ha"] / df["planted_area_ha"].replace(0, np.nan)).clip(0, 1).fillna(0)
    df["year"] = pd.to_numeric(df["season_year"].str.extract(r"(\d{4})")[0], errors="coerce")
    df["season"] = df["season_year"].str.extract(r"(?i)(wet|dry)")[0].str.title().fillna("All")

    # Target: yield_level = tercile of yield (rank first so ties never break qcut)
    df["yield_level"] = pd.qcut(df["yield_tons_per_ha"].rank(method="first"), 3, labels=LEVELS).astype(str)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# DATA MINING: CLASSIFICATION
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Training Random Forest and Decision Tree...")
def train_models(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df["yield_level"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    def make_pre():
        return ColumnTransformer([
            ("num", "passthrough", F_NUM),
            ("ord", OrdinalEncoder(categories=[LEVELS], handle_unknown="use_encoded_value",
                                   unknown_value=-1), F_ORD),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), F_CAT),
        ])

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    }
    out = {"metrics": [], "cm": {}, "importance": {}, "split": (len(X_tr), len(X_te))}
    for name, clf in models.items():
        pipe = Pipeline([("pre", make_pre()), ("clf", clf)]).fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        out["metrics"].append({
            "Model": name,
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_te, pred, average="weighted", zero_division=0),
            "F1-score": f1_score(y_te, pred, average="weighted", zero_division=0),
        })
        out["cm"][name] = confusion_matrix(y_te, pred, labels=LEVELS)

        # Importance per encoded column, then summed back to the original feature
        names = [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]
        imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names)
        agg = {}
        for n, v in imp.items():
            base = next((c for c in F_CAT if n.startswith(c + "_")), n)
            agg[base] = agg.get(base, 0) + v
        out["importance"][name] = (pd.Series(agg).sort_values(ascending=False)
                                   .rename("importance").reset_index().rename(columns={"index": "feature"}))
    out["metrics"] = pd.DataFrame(out["metrics"]).round(3)
    return out


# ----------------------------------------------------------------------------
# DATA MINING: CLUSTERING (barangay level)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def barangay_profile(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(is_high=(df["flood_exposure_level"] == "High").astype(float))
    g = d.groupby("barangay")
    prof = g.agg(records=("barangay", "size"),
                 avg_yield=("yield_tons_per_ha", "mean"),
                 yield_std=("yield_tons_per_ha", "std"),
                 avg_fert=("fertilizer_kg_per_ha", "mean"),
                 avg_rain=("rainfall_mm", "mean"),
                 avg_flooded_ratio=("flooded_ratio", "mean"),
                 total_flooded_ha=("flooded_area_ha", "sum"),
                 total_planted_ha=("planted_area_ha", "sum"),
                 pct_high_flood=("is_high", "mean")).reset_index()
    prof["pct_high_flood"] *= 100
    prof["yield_std"] = prof["yield_std"].fillna(0)
    return prof


def _z(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / (sd if sd > 0 else 1)


@st.cache_data(show_spinner=False)
def run_kmeans(prof: pd.DataFrame) -> Optional[dict]:
    n = len(prof)
    if n < 4:
        return None
    X = StandardScaler().fit_transform(prof[CL_FEATS])      # scaling is required for K-Means
    ks = list(range(2, min(8, n - 1) + 1))
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_))
    best_k = ks[int(np.argmax(sil))]                         # k with best Silhouette Score
    prof = prof.copy()
    prof["cluster"] = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(X)

    # Vulnerability score: more flooding + lower yield = more vulnerable
    prof["vuln_score"] = _z(prof["avg_flooded_ratio"]) + _z(prof["pct_high_flood"]) - _z(prof["avg_yield"])
    order = prof.groupby("cluster")["vuln_score"].mean().sort_values(ascending=False).index.tolist()
    tags = {}
    for rank, c in enumerate(order):
        if rank == 0:
            tags[c] = f"Cluster {c} - Most Vulnerable"
        elif rank == len(order) - 1:
            tags[c] = f"Cluster {c} - Least Vulnerable"
        else:
            tags[c] = f"Cluster {c} - Moderately Vulnerable"
    prof["cluster_label"] = prof["cluster"].map(tags)
    cprof = (prof.groupby("cluster_label")
             .agg(barangays=("barangay", lambda s: ", ".join(sorted(s))), n=("barangay", "size"),
                  avg_yield=("avg_yield", "mean"), avg_fert=("avg_fert", "mean"),
                  avg_rain=("avg_rain", "mean"), flooded_ratio=("avg_flooded_ratio", "mean"),
                  pct_high_flood=("pct_high_flood", "mean"))
             .round(2).reset_index())
    return {"ks": ks, "inertia": inertia, "sil": sil, "best_k": best_k,
            "prof": prof, "cprof": cprof, "worst": tags[order[0]]}


# ----------------------------------------------------------------------------
# DECISION SUPPORT
# ----------------------------------------------------------------------------
def _norm(s: pd.Series) -> pd.Series:
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0


def fert_sweet_spot(df: pd.DataFrame):
    """Fertilizer range (kg/ha) whose records have the highest median yield."""
    bins = pd.cut(df["fertilizer_kg_per_ha"], bins=5)
    med = df.groupby(bins, observed=True)["yield_tons_per_ha"].median()
    best = med.idxmax()
    return float(best.left), float(best.right)


def priority_table(df: pd.DataFrame) -> pd.DataFrame:
    p = barangay_profile(df).copy()
    p["flood_risk"] = 0.5 * _norm(p["avg_flooded_ratio"]) + 0.5 * _norm(p["pct_high_flood"])
    p["low_yield"] = _norm(-p["avg_yield"])
    p["instability"] = _norm(p["yield_std"])
    p["priority_score"] = 100 * (W_FLOOD * p["flood_risk"] + W_YIELD * p["low_yield"] + W_VAR * p["instability"])
    p = p.sort_values("priority_score", ascending=False).reset_index(drop=True)
    p.insert(0, "rank", p.index + 1)
    p["tier"] = pd.cut(p["priority_score"], [-1, 33, 66, 101],
                       labels=["Priority 3 (Monitor)", "Priority 2 (High)", "Priority 1 (Critical)"]).astype(str)
    return p


def recommend(row, lo: float, hi: float, muni_yield: float) -> str:
    acts = []
    if row["flood_risk"] >= 0.6:
        acts.append("Flood preparedness: early-warning drills, pre-position relief/seed stock, "
                    "promote submergence-tolerant varieties and adjusted planting calendar")
    elif row["flood_risk"] >= 0.3:
        acts.append("Flood readiness: clean drainage, monitor river/rain advisories")
    if row["avg_fert"] < lo:
        acts.append(f"Fertilizer: raise support toward {lo:.0f}-{hi:.0f} kg/ha (after soil test)")
    elif row["avg_fert"] > hi:
        acts.append(f"Fertilizer: avoid over-application (> {hi:.0f} kg/ha shows no yield gain); "
                    "promote balanced/organic blends")
    else:
        acts.append("Fertilizer: current rate is within the best-performing range - maintain")
    if row["avg_yield"] < muni_yield:
        acts.append("Technical assistance: farmer field school / seed & water management")
    return " | ".join(acts)


# ----------------------------------------------------------------------------
# SIDEBAR: DATA SOURCE + FILTERS
# ----------------------------------------------------------------------------
st.sidebar.title("🌾 Bunawan Rice DSS")
upload = st.sidebar.file_uploader("Upload your real CSV (optional)", type="csv")
st.sidebar.caption("Required columns: " + ", ".join(REQUIRED))

raw = load_data(upload.getvalue() if upload else None)
missing_cols = [c for c in REQUIRED if c not in raw.columns]
if missing_cols:
    st.error(f"Your CSV is missing required columns: {missing_cols}")
    st.stop()
if upload is None:
    st.sidebar.info("Using SYNTHETIC demo data (not real records).")

df = preprocess(raw[REQUIRED])
if len(df) < 30:
    st.error("Not enough valid rows after cleaning (need at least 30).")
    st.stop()

st.sidebar.header("Filters")
f_brgy = st.sidebar.multiselect("Barangay", sorted(df["barangay"].unique()))
f_year = st.sidebar.multiselect("Season / Year", sorted(df["season_year"].unique()))
f_flood = st.sidebar.multiselect("Flood exposure level", LEVELS)
f_yield = st.sidebar.multiselect("Yield level", LEVELS)
st.sidebar.caption("Empty filter = all values. Models are trained on the full cleaned dataset.")

dff = df.copy()
if f_brgy:
    dff = dff[dff["barangay"].isin(f_brgy)]
if f_year:
    dff = dff[dff["season_year"].isin(f_year)]
if f_flood:
    dff = dff[dff["flood_exposure_level"].isin(f_flood)]
if f_yield:
    dff = dff[dff["yield_level"].isin(f_yield)]
if dff.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# Mining results (cached)
res = train_models(df)
best_row = res["metrics"].sort_values("Accuracy", ascending=False).iloc[0]
km = run_kmeans(barangay_profile(df))
prio = priority_table(dff)
lo, hi = fert_sweet_spot(dff)
muni_yield = dff["yield_tons_per_ha"].mean()
prio["recommended_action"] = prio.apply(lambda r: recommend(r, lo, hi, muni_yield), axis=1)

# ----------------------------------------------------------------------------
# HEADER + KPI CARDS
# ----------------------------------------------------------------------------
st.title("Flood Vulnerability, Fertilizer Usage & Rice Yield - Bunawan, Agusan del Sur")
st.caption("Data Mining-Based Decision Support Dashboard for the Municipal Agriculture Office and MDRRMO")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total records", f"{len(dff):,}")
k2.metric("Average yield (t/ha)", f"{dff['yield_tons_per_ha'].mean():.2f}")
k3.metric("% High flood exposure", f"{(dff['flood_exposure_level'] == 'High').mean() * 100:.1f}%")
k4.metric(f"Best model accuracy ({best_row['Model']})", f"{best_row['Accuracy'] * 100:.1f}%")

tabs = st.tabs(["1 Data Exploration", "2 Data Mining Analysis", "3 Interactive Visualization",
                "4 Interpretation & Insights", "5 Decision Support", "6 Reporting",
                "7 Capstone Deliverables"])

# ----------------------------------------------------------------------------
# TAB 1: DATA EXPLORATION
# ----------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Dataset overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows (raw)", len(raw))
    c2.metric("Rows used after cleaning", len(df))
    c3.metric("Barangays", df["barangay"].nunique())
    st.dataframe(dff.head(20), hide_index=True)

    st.subheader("Summary statistics")
    st.dataframe(dff[NUM_COLS].describe().T.round(2))

    st.subheader("Distributions")
    a, b = st.columns(2)
    with a:
        show(px.histogram(dff, x="yield_tons_per_ha", nbins=30, color="yield_level",
                          color_discrete_map=YIELD_COLORS, title="Rice yield (t/ha)"))
        show(px.histogram(dff, x="rainfall_mm", nbins=30, title="Rainfall (mm)"))
    with b:
        show(px.histogram(dff, x="fertilizer_kg_per_ha", nbins=30, title="Fertilizer rate (kg/ha)"))
        cnt = dff["flood_exposure_level"].value_counts().reindex(LEVELS).fillna(0).reset_index()
        cnt.columns = ["flood_exposure_level", "records"]
        show(px.bar(cnt, x="flood_exposure_level", y="records", color="flood_exposure_level",
                    color_discrete_map=FLOOD_COLORS, title="Records by flood exposure level"))

    st.subheader("Correlation of numeric variables")
    show(px.imshow(dff[NUM_COLS + ["flooded_ratio"]].corr().round(2), text_auto=True,
                   color_continuous_scale="RdBu_r", zmin=-1, zmax=1))

    st.subheader("Missing-value analysis (raw data, before imputation)")
    mr = missing_report(raw[REQUIRED])
    a, b = st.columns([1, 2])
    with a:
        table(mr)
    with b:
        show(px.bar(mr, x="column", y="percent", title="% missing per column"))
    st.caption("Handling: rows with no yield are dropped; numeric gaps -> barangay median (then overall median); "
               "categorical gaps -> most frequent value.")

# ----------------------------------------------------------------------------
# TAB 2: DATA MINING ANALYSIS
# ----------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Classification: predicting yield_level (Low / Medium / High)")
    st.caption(f"yield_level = terciles of yield_tons_per_ha. 80/20 stratified split "
               f"(train={res['split'][0]}, test={res['split'][1]}), random_state=42. "
               "Weighted averages are used for Precision / Recall / F1.")
    table(res["metrics"])
    mm = res["metrics"].melt(id_vars="Model", var_name="Metric", value_name="Score")
    show(px.bar(mm, x="Metric", y="Score", color="Model", barmode="group", range_y=[0, 1]))

    pick = st.radio("Show details for", list(res["cm"]), horizontal=True)
    a, b = st.columns(2)
    with a:
        cm = pd.DataFrame(res["cm"][pick], index=LEVELS, columns=LEVELS)
        show(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                       labels=dict(x="Predicted", y="Actual", color="Count"),
                       title=f"Confusion matrix - {pick}"))
    with b:
        imp = res["importance"][pick].sort_values("importance")
        show(px.bar(imp, x="importance", y="feature", orientation="h",
                    title=f"Feature importance - {pick}"))

    st.divider()
    st.subheader("Clustering: K-Means on barangays")
    if km is None:
        st.info("At least 4 barangays are needed for clustering.")
    else:
        st.caption("Barangay-level features (flooded ratio, % high flood, rainfall, fertilizer, yield, yield "
                   "variability) are standardized. k is chosen by the highest Silhouette Score; the Elbow curve "
                   "is shown as supporting evidence.")
        a, b = st.columns(2)
        with a:
            fig = px.line(x=km["ks"], y=km["inertia"], markers=True,
                          labels=dict(x="k", y="Inertia (WCSS)"), title="Elbow Method")
            show(fig)
        with b:
            fig = px.line(x=km["ks"], y=km["sil"], markers=True,
                          labels=dict(x="k", y="Silhouette score"), title="Silhouette Score")
            fig.add_vline(x=km["best_k"], line_dash="dash", line_color="red")
            show(fig)
        st.success(f"Selected k = {km['best_k']}  |  Most vulnerable group: **{km['worst']}**")
        st.markdown("**Cluster profiles** (averages per cluster)")
        table(km["cprof"])
        show(px.scatter(km["prof"], x="avg_flooded_ratio", y="avg_yield", color="cluster_label",
                        size="records", text="barangay", title="Barangay clusters: flooded ratio vs yield",
                        labels=dict(avg_flooded_ratio="Avg flooded ratio", avg_yield="Avg yield (t/ha)")))

# ----------------------------------------------------------------------------
# TAB 3: INTERACTIVE VISUALIZATION
# ----------------------------------------------------------------------------
with tabs[2]:
    a, b = st.columns(2)
    with a:
        show(px.scatter(dff, x="flooded_ratio", y="yield_tons_per_ha", color="flood_exposure_level",
                        color_discrete_map=FLOOD_COLORS, hover_data=["barangay", "season_year"],
                        title="Flood exposure vs yield (flooded ratio = flooded ha / planted ha)"))
        show(px.box(dff, x="flood_exposure_level", y="yield_tons_per_ha", color="flood_exposure_level",
                    color_discrete_map=FLOOD_COLORS, category_orders={"flood_exposure_level": LEVELS},
                    title="Yield by flood exposure level"))
    with b:
        fig = px.scatter(dff, x="fertilizer_kg_per_ha", y="yield_tons_per_ha", color="fertilizer_type",
                         hover_data=["barangay", "season_year"], title="Fertilizer rate vs yield")
        if dff["fertilizer_kg_per_ha"].nunique() > 3:        # quadratic trend line (diminishing returns)
            co = np.polyfit(dff["fertilizer_kg_per_ha"], dff["yield_tons_per_ha"], 2)
            xs = np.linspace(dff["fertilizer_kg_per_ha"].min(), dff["fertilizer_kg_per_ha"].max(), 80)
            fig.add_trace(go.Scatter(x=xs, y=np.polyval(co, xs), mode="lines", name="Quadratic trend",
                                     line=dict(color="black", dash="dash")))
        show(fig)
        show(px.box(dff, x="fertilizer_type", y="yield_tons_per_ha", color="fertilizer_type",
                    title="Yield by fertilizer type"))
    order = dff.groupby("barangay")["yield_tons_per_ha"].median().sort_values(ascending=False).index
    show(px.box(dff, x="barangay", y="yield_tons_per_ha", color="barangay",
                category_orders={"barangay": list(order)}, title="Yield by barangay"))

    st.subheader("Drill-down by barangay")
    sel = st.selectbox("Choose a barangay", sorted(dff["barangay"].unique()))
    d = dff[dff["barangay"] == sel]
    trend = (d.groupby(["year", "season", "season_year"], as_index=False)
             .agg(avg_yield=("yield_tons_per_ha", "mean"), flooded_ha=("flooded_area_ha", "sum"))
             .sort_values(["year", "season"]))
    x1, x2 = st.columns(2)
    with x1:
        show(px.line(trend, x="season_year", y="avg_yield", markers=True, title=f"{sel}: average yield per season"))
    with x2:
        show(px.bar(trend, x="season_year", y="flooded_ha", title=f"{sel}: flooded area (ha)"))
    st.dataframe(d.drop(columns=["year"]).sort_values("season_year"), hide_index=True)

# ----------------------------------------------------------------------------
# TAB 4: INTERPRETATION & INSIGHTS
# ----------------------------------------------------------------------------
insights = []
by_flood = dff.groupby("flood_exposure_level")["yield_tons_per_ha"].mean().reindex(LEVELS).dropna()
if {"Low", "High"} <= set(by_flood.index) and by_flood["Low"] > 0:
    drop = (by_flood["Low"] - by_flood["High"]) / by_flood["Low"] * 100
    insights.append(f"Flooding hurts yield: records with HIGH flood exposure average {by_flood['High']:.2f} t/ha "
                    f"versus {by_flood['Low']:.2f} t/ha for LOW exposure ({drop:.0f}% lower).")
corr = dff["fertilizer_kg_per_ha"].corr(dff["yield_tons_per_ha"])
if pd.notna(corr):
    insights.append(f"Fertilizer and yield have a correlation of {corr:.2f}. The best-performing fertilizer range in the "
                    f"current selection is about {lo:.0f}-{hi:.0f} kg/ha; beyond it, extra fertilizer shows little or no gain.")
by_fert = dff.groupby("fertilizer_type")["yield_tons_per_ha"].mean().sort_values(ascending=False)
if len(by_fert) > 1:
    insights.append(f"Fertilizer type matters: '{by_fert.index[0]}' has the highest average yield "
                    f"({by_fert.iloc[0]:.2f} t/ha) and '{by_fert.index[-1]}' the lowest ({by_fert.iloc[-1]:.2f} t/ha).")
top_feat = res["importance"][best_row["Model"]].iloc[0]
insights.append(f"{best_row['Model']} is the best classifier ({best_row['Accuracy'] * 100:.1f}% accuracy). "
                f"Its most influential factor is '{top_feat['feature']}' (importance {top_feat['importance']:.2f}).")
if km:
    worst = km["prof"][km["prof"]["cluster_label"] == km["worst"]]["barangay"].tolist()
    insights.append(f"K-Means (k={km['best_k']}) groups barangays by vulnerability. The most vulnerable group "
                    f"contains: {', '.join(sorted(worst))}.")
insights.append(f"Highest-priority barangay for the current selection: **{prio.iloc[0]['barangay']}** "
                f"(score {prio.iloc[0]['priority_score']:.0f}/100).")

with tabs[3]:
    st.subheader("What the patterns mean (plain language)")
    for t in insights:
        st.markdown(f"- {t}")
    st.info("These insights are computed from the data currently loaded. With synthetic data they only demonstrate "
            "the method - re-read them after loading the real MAO/MDRRMO records. "
            "Patterns show association, not proven cause and effect.")
    with st.expander("How to read the model metrics"):
        st.markdown(
            "- **Accuracy**: share of test records classified into the correct yield level.\n"
            "- **Precision**: of those predicted as a class, how many were right.\n"
            "- **Recall**: of the records truly in a class, how many were found.\n"
            "- **F1-score**: balance of precision and recall.\n"
            "- **Confusion matrix**: rows = actual level, columns = predicted level.\n"
            "- **Feature importance**: which inputs the model relied on most.")

# ----------------------------------------------------------------------------
# TAB 5: DECISION SUPPORT
# ----------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Priority barangays")
    st.caption(f"Priority score (0-100) = {W_FLOOD:.0%} flood risk (flooded ratio + % high-flood records) + "
               f"{W_YIELD:.0%} low yield + {W_VAR:.0%} yield instability. Scores are relative to the selected data.")
    show_cols = ["rank", "barangay", "tier", "priority_score", "avg_yield", "avg_fert",
                 "avg_flooded_ratio", "pct_high_flood"]
    table(prio[show_cols].round(2))
    show(px.bar(prio, x="barangay", y="priority_score", color="tier", title="Priority score by barangay"))

    st.subheader("Recommended actions")
    table(prio[["rank", "barangay", "recommended_action"]])

    st.subheader("Fertilizer allocation planner")
    bags = st.number_input("Available fertilizer support (50-kg bags)", min_value=0, value=500, step=50)
    w = prio["priority_score"] * prio["total_planted_ha"]
    alloc = prio[["barangay", "priority_score", "total_planted_ha"]].copy()
    alloc["suggested_bags"] = (bags * w / w.sum()).round(0).astype(int) if w.sum() > 0 else 0
    table(alloc.round(1))
    st.caption("Allocation is proportional to priority score x planted area. Adjust with MAO field knowledge.")

    st.subheader("Flood preparedness checklist (MDRRMO)")
    crit = prio[prio["flood_risk"] >= 0.6]["barangay"].tolist()
    st.markdown(f"- High flood-risk barangays: **{', '.join(crit) if crit else 'none in current selection'}**\n"
                "- Before the wet season: pre-position seeds, relief goods and boats; test early-warning channels.\n"
                "- Coordinate planting calendars with rainfall outlooks so harvest avoids peak flooding.\n"
                "- After flooding: damage assessment, replanting seed, and crop-insurance (PCIC) claims support.")

# ----------------------------------------------------------------------------
# TAB 6: REPORTING
# ----------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Download reports")
    summary = prio[["rank", "barangay", "tier", "priority_score", "records", "avg_yield", "avg_fert",
                    "avg_rain", "avg_flooded_ratio", "pct_high_flood", "recommended_action"]].round(2)

    lines = ["# Bunawan Flood, Fertilizer and Rice Yield Report",
             "", f"Records analysed: {len(dff)} (of {len(df)} cleaned rows)",
             f"Average yield: {dff['yield_tons_per_ha'].mean():.2f} t/ha",
             f"High flood exposure: {(dff['flood_exposure_level'] == 'High').mean() * 100:.1f}%",
             "", "## Model performance (80/20 split)", df_to_md(res["metrics"]),
             "", "## Key insights"] + [f"- {t.replace('**', '')}" for t in insights]
    if km:
        lines += ["", f"## Clusters (k={km['best_k']})", df_to_md(km["cprof"])]
    lines += ["", "## Priority barangays", df_to_md(summary[["rank", "barangay", "tier", "priority_score",
                                                              "avg_yield", "avg_fert"]]),
              "", "## Recommended actions"] + [f"- {r.barangay}: {r.recommended_action}" for r in summary.itertuples()]
    if upload is None:
        lines += ["", "NOTE: generated from SYNTHETIC demo data."]
    report_md = "\n".join(lines)

    a, b, c = st.columns(3)
    a.download_button("⬇ Priority summary (CSV)", summary.to_csv(index=False).encode(),
                      "bunawan_priority_summary.csv", "text/csv")
    b.download_button("⬇ Filtered data (CSV)", dff.to_csv(index=False).encode(),
                      "bunawan_filtered_data.csv", "text/csv")
    c.download_button("⬇ Full report (Markdown)", report_md.encode(), "bunawan_report.md", "text/markdown")
    with st.expander("Preview report"):
        st.markdown(report_md)

# ----------------------------------------------------------------------------
# TAB 7: CAPSTONE DELIVERABLES (maps the course deliverables table to this app)
# ----------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Capstone deliverables checklist")
    table(pd.DataFrame({
        "Deliverable": ["Research title proposal", "Problem justification", "Dataset feasibility",
                        "Related literature", "Methodology", "System design",
                        "Expected decision-support outputs", "Research presentation"],
        "Where covered": ["Section 1 below", "Section 2 below", "Section 3 below + Tab 1",
                          "Section 4 below (fill in)", "Section 5 below + Tab 2",
                          "Section 6 below + whole dashboard", "Section 7 below + Tabs 4-5", "Section 8 below"]}))

    with st.expander("1. Research title proposal (three titles, domains, beneficiaries)", expanded=True):
        table(pd.DataFrame({
            "Proposed title": [
                "Data Mining-Based Analysis of Flood Vulnerability, Fertilizer Usage, and Rice Yield Prediction in Bunawan",
                "Development of a Data Mining-Based Farmer Profiling and Agricultural Assistance Analysis System in Bunawan, Agusan del Sur",
                "Development of a Data Mining-Based Agricultural Post-Harvest Loss Prediction and Storage Monitoring System in Bunawan, Agusan del Sur"],
            "Domain": ["Agriculture + disaster risk", "Agriculture / social services", "Agriculture / post-harvest"],
            "Beneficiaries": ["Municipal Agriculture Office, MDRRMO, rice farmers",
                              "Municipal Agriculture Office, farmers' associations, LGU",
                              "Farmers, cooperatives, Municipal Agriculture Office"]}))
        st.caption("This dashboard implements Title 1.")

    with st.expander("2. Problem justification"):
        st.markdown(
            "The Municipal Agriculture Office and MDRRMO each keep records (rice yield and fertilizer use; flood "
            "exposure and affected area), but they are not analysed together. Decision-makers cannot easily tell "
            "(1) which barangays are flood-vulnerable, (2) how fertilizer use relates to yield, and (3) where to "
            "prioritise support. This study integrates the records and applies data mining to answer those questions.")

    with st.expander("3. Dataset feasibility (source, sample records, attributes, access plan)"):
        st.markdown("**Planned sources:** Municipal Agriculture Office (yield, fertilizer, planted area), "
                    "MDRRMO (flood exposure, flooded area), PAGASA or local rain gauge (rainfall).")
        st.markdown("**Attributes**")
        table(pd.DataFrame({
            "Attribute": REQUIRED,
            "Type": ["Categorical", "Categorical/time", "Ordinal", "Numeric", "Categorical", "Numeric",
                     "Numeric", "Numeric", "Numeric (target)"]}))
        st.markdown("**Sample records** (current data)")
        st.dataframe(raw[REQUIRED].head(5), hide_index=True)
        st.markdown(
            "**Access plan:** (1) request letter / data-sharing agreement with the Municipal Agriculture Office "
            "and MDRRMO; (2) ask for barangay-level, season-level records (no personal information) in CSV/Excel; "
            "(3) follow the Data Privacy Act and anonymise any farmer-level fields; (4) validate against records "
            "with the offices; (5) until then, use the synthetic CSV only to test the system.")

    with st.expander("4. Related literature (to complete)"):
        st.markdown(
            "Add 8-15 peer-reviewed or official sources (APA 7). Suggested search topics:\n"
            "- machine learning / data mining for crop yield prediction (Random Forest, Decision Tree)\n"
            "- flood vulnerability assessment and clustering of communities (K-Means)\n"
            "- fertilizer use efficiency and rice yield response in the Philippines (PhilRice, DA)\n"
            "- agricultural dashboards / decision-support systems for LGUs\n\n"
            "Existing systems to compare: DA Rice Crop Manager (PhilRice), PAGASA flood advisories, "
            "PhilRice and DA-RFO reporting tools. Verify every citation yourself before submitting.")

    with st.expander("5. Methodology (data mining techniques and evaluation metrics)"):
        table(pd.DataFrame({
            "Step": ["Preprocessing", "Classification", "Clustering", "Evaluation"],
            "Technique": ["Drop rows without yield; median/mode imputation; one-hot + ordinal encoding; scaling for K-Means",
                          "Random Forest and Decision Tree to predict yield_level (80/20 stratified split)",
                          "K-Means on barangay profiles; k via Elbow + Silhouette",
                          "Accuracy, Precision, Recall, F1-score, confusion matrix, feature importance, silhouette score"]}))

    with st.expander("6. System design (wireframe, modules, architecture)"):
        st.graphviz_chart("""
        digraph G { rankdir=LR; node [shape=box, style=rounded];
          "MAO: yield & fertilizer" -> "CSV data store";
          "MDRRMO: flood records" -> "CSV data store";
          "Rainfall data" -> "CSV data store";
          "CSV data store" -> "Preprocessing";
          "Preprocessing" -> "Data mining (RF, DT, K-Means)";
          "Data mining (RF, DT, K-Means)" -> "Streamlit + Plotly dashboard";
          "Streamlit + Plotly dashboard" -> "Decision-makers (MAO, MDRRMO, LGU)"; }
        """)
        table(pd.DataFrame({
            "Module": ["Data upload & filters", "Data exploration", "Data mining analysis",
                       "Interactive visualization", "Interpretation & insights", "Decision support", "Reporting"],
            "Purpose": ["Load CSV, filter by barangay/season/flood/yield", "Overview, stats, missing values",
                        "Models, metrics, clusters", "Charts and drill-down", "Plain-language findings",
                        "Priority barangays and actions", "CSV and report downloads"]}))
        st.code("""+--------------------------------------------------------------+
| SIDEBAR: upload CSV | barangay | season | flood | yield filters |
+--------------------------------------------------------------+
| KPI: total records | avg yield | % high flood | model accuracy |
+--------------------------------------------------------------+
| TABS: Explore | Mining | Visualize | Insights | Decide | Report|
|  (charts, tables, maps of results)                           |
+--------------------------------------------------------------+
| RECOMMENDATION PANEL (top-priority barangays + actions)      |
+--------------------------------------------------------------+""", language="text")

    with st.expander("7. Expected decision-support outputs"):
        table(pd.DataFrame({
            "Decision / intervention / policy": [
                "Which barangays get flood-preparedness resources first",
                "How to allocate subsidised fertilizer",
                "Which barangays need technical assistance",
                "Planting-calendar adjustment before the wet season"],
            "Supported by": ["Cluster labels + priority score", "Fertilizer sweet spot + allocation planner",
                             "Low-yield / unstable barangays", "Flood exposure vs rainfall patterns"]}))

    with st.expander("8. Research presentation (oral defense)"):
        st.markdown(
            "**Suggested flow (10-12 min):** problem -> objectives -> dataset -> methodology -> live dashboard demo "
            "(KPIs, mining tab, decision tab) -> insights -> limitations -> recommendations.\n\n"
            "**Likely panel questions:** Why terciles for yield_level? Why was k chosen this way? How did you avoid "
            "leakage? How do you handle missing data? What if the real data is small or imbalanced? How will the "
            "offices actually use the dashboard? What are the limitations of synthetic data?")

# ----------------------------------------------------------------------------
# RECOMMENDATION PANEL (bottom)
# ----------------------------------------------------------------------------
st.divider()
st.subheader("📌 Recommendation panel")
top = prio.head(3)
cols = st.columns(len(top))
for col, (_, r) in zip(cols, top.iterrows()):
    with col:
        st.markdown(f"**#{int(r['rank'])} {r['barangay']}**  \n{r['tier']} - score {r['priority_score']:.0f}")
        st.write(r["recommended_action"])
