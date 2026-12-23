"""Streamlit dashboard for the customer segments.  Run: streamlit run app.py"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from segmentation.generate_data import generate  # noqa: E402
from segmentation.pipeline import action_for, segment  # noqa: E402

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="wide")
st.title("🛍️ Customer Segmentation (RFM + K-Means)")


@st.cache_data
def load(upload) -> pd.DataFrame:
    if upload is None:
        sample = ROOT / "data" / "transactions.csv"
        return pd.read_csv(sample) if sample.exists() else generate()
    return pd.read_excel(upload) if upload.name.endswith((".xlsx", ".xls")) else pd.read_csv(upload)


with st.sidebar:
    upload = st.file_uploader("Transactions (UCI Online Retail columns)", type=["csv", "xlsx"])
    auto = st.checkbox("Choose k automatically (best silhouette)", value=True)
    k = None if auto else st.slider("Number of segments (k)", 2, 8, 5)

res = segment(load(upload), k)
c = res.customers
best = res.k_scores.set_index("k").loc[res.k, "silhouette"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Customers", f"{len(c):,}")
m2.metric("Segments", res.k)
m3.metric("Silhouette score", f"{best:.2f}")
m4.metric("Total revenue", f"R {c['Monetary'].sum():,.0f}")

left, right = st.columns(2)
with left:
    st.subheader("Revenue share by segment")
    st.bar_chart(res.profile["RevenueShare"] * 100)
with right:
    st.subheader("Recency vs spend")
    st.scatter_chart(c.reset_index(), x="Recency", y="Monetary", color="Segment")

st.subheader("Segment profiles and suggested actions")
table = res.profile.reset_index()
table["Action"] = table["Segment"].map(action_for)
st.dataframe(table, hide_index=True, use_container_width=True)

with st.expander("How was k chosen?"):
    st.line_chart(res.k_scores.set_index("k")[["silhouette"]])
    st.caption("Silhouette measures how well separated the clusters are (higher is better).")

st.download_button("Download customer segments (CSV)", c.to_csv(), "customer_segments.csv", "text/csv")
