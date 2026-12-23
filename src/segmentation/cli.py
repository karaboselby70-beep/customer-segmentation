"""python -m segmentation.cli data/transactions.csv [--k 4] [--out output/]"""

import argparse
from pathlib import Path

import pandas as pd

from .pipeline import action_for, segment


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Segment customers with RFM + K-Means")
    ap.add_argument("transactions", help="CSV or Excel file with UCI Online Retail columns")
    ap.add_argument("--k", type=int, help="Number of clusters (default: best silhouette)")
    ap.add_argument("--out", default="output", help="Folder for customer_segments.csv and segment_profile.csv")
    a = ap.parse_args(argv)

    path = Path(a.transactions)
    df = pd.read_excel(path) if path.suffix in {".xlsx", ".xls"} else pd.read_csv(path)
    res = segment(df, a.k)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.customers.to_csv(out / "customer_segments.csv")
    res.profile.to_csv(out / "segment_profile.csv")

    best = res.k_scores.set_index("k").loc[res.k, "silhouette"]
    print(f"Customers: {len(res.customers):,}   k = {res.k}   silhouette = {best:.3f}\n")
    print(f"{'Segment':<18}{'Customers':>10}{'Recency':>9}{'Orders':>8}{'Avg spend':>12}{'Revenue %':>11}  Suggested action")
    for name, r in res.profile.iterrows():
        print(f"{name:<18}{int(r.Customers):>10}{r.Recency:>9.0f}{r.Frequency:>8.1f}{'R ' + format(r.Monetary, ',.0f'):>12}"
              f"{r.RevenueShare:>11.1%}  {action_for(name)}")
    print(f"\nSaved {out/'customer_segments.csv'} and {out/'segment_profile.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
