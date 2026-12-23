"""Rebuild the charts in docs/ from the sample data: python scripts/make_docs_images.py"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from segmentation.generate_data import generate  # noqa: E402
from segmentation.pipeline import segment  # noqa: E402

res = segment(generate())
c, prof, ks = res.customers, res.profile, res.k_scores
colors = dict(zip(prof.index, ["#2a78d6", "#10b981", "#f59e0b", "#8b5cf6", "#9ca3af", "#ef4444", "#0ea5e9", "#a3a3a3"]))

# Elbow + silhouette
fig, ax1 = plt.subplots(figsize=(7, 3.4))
ax1.plot(ks["k"], ks["inertia"], "o-", color="#2a78d6")
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Inertia (elbow)", color="#2a78d6")
ax2 = ax1.twinx()
ax2.plot(ks["k"], ks["silhouette"], "s--", color="#f59e0b")
ax2.set_ylabel("Silhouette (higher is better)", color="#f59e0b")
ax2.axvline(res.k, color="#9ca3af", lw=1, ls=":")
ax1.set_title(f"Choosing k: best silhouette at k = {res.k}")
fig.tight_layout()
fig.savefig(ROOT / "docs" / "choosing_k.png", dpi=150)
plt.close(fig)

# Scatter of segments
fig, ax = plt.subplots(figsize=(7, 4))
for name, g in c.groupby("Segment"):
    ax.scatter(g["Recency"], g["Monetary"], s=10, alpha=0.6, label=name, color=colors[name])
ax.set_yscale("log")
ax.set_xlabel("Days since last order (Recency)")
ax.set_ylabel("Total spend, R (log scale)")
ax.set_title("Customers by segment")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "docs" / "segments_scatter.png", dpi=150)
plt.close(fig)

# Customers vs revenue share
fig, ax = plt.subplots(figsize=(7, 3.4))
names = list(prof.index)
cust_share = prof["Customers"] / prof["Customers"].sum() * 100
x = range(len(names))
ax.bar([i - 0.2 for i in x], cust_share, 0.4, label="% of customers", color="#9ca3af")
ax.bar([i + 0.2 for i in x], prof["RevenueShare"] * 100, 0.4, label="% of revenue", color="#2a78d6")
ax.set_xticks(list(x), names, fontsize=8)
ax.set_ylabel("%")
ax.set_title("A small group brings in most of the revenue")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "docs" / "revenue_share.png", dpi=150)
print("Saved 3 charts to docs/")
