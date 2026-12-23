"""Clean transactions, build RFM features, choose k, cluster and name segments."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

REQUIRED = {"InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows without a customer, cancelled invoices and non-positive values."""
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    df = df.dropna(subset=["CustomerID"]).copy()
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    return df


def rfm(df: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """Recency (days since last order), Frequency (orders) and Monetary (total spend) per customer."""
    snapshot = snapshot or df["InvoiceDate"].max() + pd.Timedelta(days=1)
    out = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda d: (snapshot - d.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
    )
    return out.round({"Monetary": 2})


def scale(features: pd.DataFrame) -> np.ndarray:
    """Log-transform (RFM is heavily skewed) then standardise."""
    return StandardScaler().fit_transform(np.log1p(features[["Recency", "Frequency", "Monetary"]]))


def evaluate_k(X: np.ndarray, k_values=range(2, 9), seed: int = 42) -> pd.DataFrame:
    """Inertia (for the elbow plot) and silhouette score for each k."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def name_segments(profile: pd.DataFrame) -> dict[int, str]:
    """Give each cluster a business name from its average R, F and M."""
    r_med, f_med, m_med = profile["Recency"].median(), profile["Frequency"].median(), profile["Monetary"].median()
    names = {}
    for cid, row in profile.iterrows():
        recent = row["Recency"] <= r_med
        frequent = row["Frequency"] >= f_med
        big = row["Monetary"] >= m_med
        if recent and frequent and big:
            name = "Champions"
        elif recent and (frequent or big):
            name = "Loyal Customers"
        elif recent:
            name = "New Customers"
        elif frequent or big:
            name = "At Risk"
        else:
            name = "Hibernating"
        names[cid] = name
    # Only the highest-spending "Champions" cluster keeps that name; other
    # recent, frequent, high-spending clusters are Loyal Customers.
    champs = [c for c in names if names[c] == "Champions"]
    for cid in sorted(champs, key=lambda c: -profile.loc[c, "Monetary"])[1:]:
        names[cid] = "Loyal Customers"
    # Any remaining duplicates get a number.
    seen: dict[str, int] = {}
    for cid in sorted(names, key=lambda c: -profile.loc[c, "Monetary"]):
        n = names[cid]
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[cid] = f"{n} {seen[n]}"
    return names


@dataclass
class SegmentationResult:
    customers: pd.DataFrame  # RFM + Cluster + Segment per customer
    profile: pd.DataFrame    # one row per segment
    k_scores: pd.DataFrame
    k: int


def segment(transactions: pd.DataFrame, k: int | None = None, seed: int = 42) -> SegmentationResult:
    """Full pipeline. If k is None, pick the k with the best silhouette score."""
    features = rfm(clean(transactions))
    if len(features) < 10:
        raise ValueError("Need at least 10 customers to segment.")
    X = scale(features)
    scores = evaluate_k(X, range(2, min(9, len(features))), seed)
    k = k or int(scores.loc[scores["silhouette"].idxmax(), "k"])
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    customers = features.assign(Cluster=labels)
    prof = customers.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    names = name_segments(prof)
    customers["Segment"] = customers["Cluster"].map(names)
    profile = (
        customers.groupby("Segment")
        .agg(Customers=("Cluster", "size"), Recency=("Recency", "mean"),
             Frequency=("Frequency", "mean"), Monetary=("Monetary", "mean"),
             Revenue=("Monetary", "sum"))
        .assign(RevenueShare=lambda d: d["Revenue"] / d["Revenue"].sum())
        .sort_values("Monetary", ascending=False)
        .round({"Recency": 1, "Frequency": 1, "Monetary": 2, "Revenue": 2, "RevenueShare": 3})
    )
    return SegmentationResult(customers, profile, scores, k)


ACTIONS = {
    "Champions": "Reward them: early access, loyalty perks, ask for reviews.",
    "Loyal Customers": "Upsell bundles and invite them to a loyalty programme.",
    "New Customers": "Onboarding emails and a second-order discount.",
    "At Risk": "Win-back campaign with a personal offer before they leave.",
    "Hibernating": "Low-cost reactivation email; don't overspend on them.",
}


def action_for(segment_name: str) -> str:
    return ACTIONS.get(segment_name.rstrip(" 0123456789"), "Review this group.")
