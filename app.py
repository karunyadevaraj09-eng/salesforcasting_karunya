import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Product Demand Segmentation", layout="wide")

# ----------------------------------------------------------------------
# DATA LOADING
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d/%m/%Y", errors="coerce")
    df["Year"] = df["Order Date"].dt.year
    df["YearMonth"] = df["Order Date"].dt.to_period("M")
    return df


@st.cache_data
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transaction-level data to Sub-Category level features."""
    # Total sales volume
    total_sales = df.groupby("Sub-Category")["Sales"].sum().rename("Total_Sales")

    # YoY growth rate: compare the two most recent full years present in the data
    years = sorted(df["Year"].dropna().unique())
    last_year, prev_year = years[-1], years[-2]
    yearly = df.groupby(["Sub-Category", "Year"])["Sales"].sum().unstack(fill_value=0)
    growth = (
        (yearly[last_year] - yearly[prev_year]) / yearly[prev_year].replace(0, np.nan) * 100
    ).rename("YoY_Growth_%")

    # Sales volatility: standard deviation of monthly sales totals
    monthly = df.groupby(["Sub-Category", "YearMonth"])["Sales"].sum().reset_index()
    volatility = monthly.groupby("Sub-Category")["Sales"].std().rename("Sales_Volatility")

    # Average order value: mean of order-level totals within each sub-category
    order_level = df.groupby(["Sub-Category", "Order ID"])["Sales"].sum().reset_index()
    aov = order_level.groupby("Sub-Category")["Sales"].mean().rename("Avg_Order_Value")

    feats = pd.concat([total_sales, growth, volatility, aov], axis=1).reset_index()
    feats = feats.fillna(0)
    return feats, last_year, prev_year


def label_cluster(row) -> str:
    """Rule-based, human-readable label from a cluster's mean feature profile."""
    high_volume = row["Total_Sales"] >= row["Total_Sales_median"]
    high_growth = row["YoY_Growth_%"] >= 10
    declining = row["YoY_Growth_%"] <= -10
    high_volatility = row["Sales_Volatility"] >= row["Sales_Volatility_median"]

    if declining:
        return "Declining Demand"
    if high_growth and not high_volume:
        return "Growing Demand"
    if high_volume and not high_volatility:
        return "High Volume, Stable Demand"
    if not high_volume and high_volatility:
        return "Low Volume, High Volatility"
    if high_volume and high_volatility:
        return "High Volume, Volatile Demand"
    return "Low Volume, Stable Demand"


STOCKING_STRATEGY = {
    "High Volume, Stable Demand": (
        "Keep high base stock with automated reorder points. Demand is predictable, "
        "so bulk purchasing and long-term supplier contracts reduce unit cost with low risk."
    ),
    "Growing Demand": (
        "Increase safety stock ahead of the trend and re-forecast frequently. "
        "Favor flexible/short-cycle suppliers so you can scale up quickly without overcommitting."
    ),
    "Declining Demand": (
        "Reduce stock levels and shift to just-in-time or made-to-order replenishment. "
        "Avoid long-term purchase commitments; consider promotions to clear existing inventory."
    ),
    "Low Volume, High Volatility": (
        "Hold minimal safety stock but plan for demand spikes with a backup/rush supplier. "
        "Use frequent, small replenishment cycles instead of large infrequent orders."
    ),
    "High Volume, Volatile Demand": (
        "Maintain a solid safety-stock buffer sized to the volatility, and use dynamic "
        "reorder points (e.g. rolling 3-month average) rather than a fixed static level."
    ),
    "Low Volume, Stable Demand": (
        "Keep lean, predictable stock levels. Order in small, regular batches and avoid "
        "tying up capital in inventory that doesn't move quickly."
    ),
}


@st.cache_data
def run_clustering(feats: pd.DataFrame, k: int):
    feature_cols = ["Total_Sales", "YoY_Growth_%", "Sales_Volatility", "Avg_Order_Value"]
    X = feats[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = km.fit_predict(X_scaled)

    result = feats.copy()
    result["Cluster"] = clusters

    # Meaningful labels based on cluster-mean feature profile
    cluster_means = result.groupby("Cluster")[feature_cols].mean()
    cluster_means["Total_Sales_median"] = result["Total_Sales"].median()
    cluster_means["Sales_Volatility_median"] = result["Sales_Volatility"].median()
    cluster_means["Label"] = cluster_means.apply(label_cluster, axis=1)
    label_map = cluster_means["Label"].to_dict()
    result["Segment"] = result["Cluster"].map(label_map)

    # PCA to 2D for plotting
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    result["PC1"] = coords[:, 0]
    result["PC2"] = coords[:, 1]
    explained_var = pca.explained_variance_ratio_

    return result, X_scaled, explained_var


@st.cache_data
def elbow_data(X_scaled, k_range=range(2, 9)):
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
    return list(k_range), inertias


# ----------------------------------------------------------------------
# APP
# ----------------------------------------------------------------------
st.title("Page 4 — Product Demand Segments")
st.caption("Task 6: Product Demand Segmentation using K-Means Clustering")

df = load_data()
feats, last_year, prev_year = build_features(df)

with st.sidebar:
    st.header("Settings")
    st.write(f"Sub-categories: **{len(feats)}**")
    st.write(f"YoY growth compares **{last_year}** vs **{prev_year}**")
    k = st.slider("Number of clusters (k)", min_value=2, max_value=6, value=4)
    st.markdown("---")
    st.markdown(
        "**Features used**\n"
        "- Total sales volume\n"
        "- YoY sales growth rate\n"
        "- Sales volatility (std of monthly sales)\n"
        "- Average order value"
    )

# Run clustering once to get scaled features for the elbow plot
_, X_scaled, _ = run_clustering(feats, k)
ks, inertias = elbow_data(X_scaled)

st.subheader("1. Elbow Method — choosing the optimal k")
elbow_fig = go.Figure()
elbow_fig.add_trace(go.Scatter(x=ks, y=inertias, mode="lines+markers", line=dict(color="#6C5CE7")))
elbow_fig.add_vline(x=k, line_dash="dash", line_color="red", annotation_text=f"selected k={k}")
elbow_fig.update_layout(
    xaxis_title="Number of clusters (k)",
    yaxis_title="Inertia (within-cluster sum of squares)",
    height=350,
    margin=dict(t=20, b=20),
)
st.plotly_chart(elbow_fig, use_container_width=True)
st.caption(
    "Look for the 'elbow' — the point where adding more clusters stops giving a large drop "
    "in inertia. Use the slider in the sidebar to set k for the analysis below."
)

result, X_scaled, explained_var = run_clustering(feats, k)

st.subheader("2. Cluster Scatter Plot (PCA-reduced to 2D)")
fig = px.scatter(
    result,
    x="PC1",
    y="PC2",
    color="Segment",
    hover_name="Sub-Category",
    hover_data={
        "Total_Sales": ":,.0f",
        "YoY_Growth_%": ":.1f",
        "Sales_Volatility": ":,.0f",
        "Avg_Order_Value": ":,.0f",
        "PC1": False,
        "PC2": False,
    },
    text="Sub-Category",
    height=550,
)
fig.update_traces(textposition="top center", marker=dict(size=14, line=dict(width=1, color="white")))
fig.update_layout(
    xaxis_title=f"PC1 ({explained_var[0]*100:.1f}% variance)",
    yaxis_title=f"PC2 ({explained_var[1]*100:.1f}% variance)",
    legend_title="Demand Segment",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("3. Sub-Categories by Demand Cluster")
display_cols = ["Sub-Category", "Segment", "Total_Sales", "YoY_Growth_%", "Sales_Volatility", "Avg_Order_Value"]
table = result[display_cols].sort_values(["Segment", "Total_Sales"], ascending=[True, False]).reset_index(drop=True)
st.dataframe(
    table.style.format(
        {
            "Total_Sales": "${:,.0f}",
            "YoY_Growth_%": "{:.1f}%",
            "Sales_Volatility": "{:,.0f}",
            "Avg_Order_Value": "${:,.0f}",
        }
    ),
    use_container_width=True,
)

st.subheader("4. Recommended Stocking Strategy per Cluster")
for segment in sorted(result["Segment"].unique()):
    members = result.loc[result["Segment"] == segment, "Sub-Category"].tolist()
    strategy = STOCKING_STRATEGY.get(segment, "Review this cluster's profile manually to set a strategy.")
    with st.expander(f"**{segment}**  —  {', '.join(members)}", expanded=True):
        st.write(strategy)

st.markdown("---")
st.caption(
    "Data source: Sample Superstore `train.csv`. Clustering: K-Means (scikit-learn) on "
    "standardized features; dimensionality reduction via PCA for visualization only — "
    "clustering itself runs on all four original features."
)
