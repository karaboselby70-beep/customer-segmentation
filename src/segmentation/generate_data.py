"""Generate a realistic, synthetic online-shop transaction file.

The columns match the public UCI "Online Retail" dataset, so the same pipeline
runs on the real data too. Customers are drawn from five hidden behaviour
types; the model is never told which, it has to find them.

Usage: python -m segmentation.generate_data --customers 1500 --out data/transactions.csv
"""

import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

PRODUCTS = [
    ("P100", "Rooibos Tea Gift Box", 89.0), ("P101", "Ceramic Coffee Mug", 65.0),
    ("P102", "Beaded Keyring", 35.0), ("P103", "Shweshwe Cushion Cover", 249.0),
    ("P104", "Scented Soy Candle", 129.0), ("P105", "Leather Notebook", 199.0),
    ("P106", "Bamboo Cutting Board", 159.0), ("P107", "Wireless Earbuds", 599.0),
    ("P108", "Cotton Tote Bag", 79.0), ("P109", "Desk Plant in Pot", 119.0),
    ("P110", "Woven Basket", 329.0), ("P111", "Hand Cream Set", 149.0),
]
PROVINCES = ["Gauteng", "Western Cape", "KwaZulu-Natal", "Eastern Cape", "Free State",
             "Limpopo", "Mpumalanga", "North West", "Northern Cape"]
PROVINCE_WEIGHTS = [0.32, 0.20, 0.17, 0.08, 0.05, 0.06, 0.05, 0.05, 0.02]

# name: (share of customers, orders per year, items per order, price multiplier, days since last order range)
BEHAVIOURS = {
    "big_spender": (0.08, (18, 40), (6, 14), 1.6, (0, 20)),
    "loyal": (0.22, (8, 18), (3, 8), 1.0, (0, 45)),
    "new": (0.18, (1, 3), (1, 4), 1.0, (0, 40)),
    "at_risk": (0.17, (6, 14), (3, 8), 1.1, (120, 220)),
    "lost": (0.35, (1, 3), (1, 3), 0.9, (200, 360)),
}


def generate(n_customers: int = 1500, seed: int = 42, end: datetime = datetime(2026, 11, 30)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(BEHAVIOURS)
    shares = [BEHAVIOURS[n][0] for n in names]
    rows, invoice = [], 500000
    for cust in range(n_customers):
        kind = names[rng.choice(len(names), p=shares)]
        _, orders_rng, items_rng, price_mult, last_rng = BEHAVIOURS[kind]
        province = PROVINCES[rng.choice(len(PROVINCES), p=PROVINCE_WEIGHTS)]
        n_orders = int(rng.integers(orders_rng[0], orders_rng[1] + 1))
        last = end - timedelta(days=int(rng.integers(last_rng[0], last_rng[1] + 1)))
        span = 365 if kind != "new" else int(rng.integers(5, 60))
        dates = sorted(last - timedelta(days=int(d)) for d in rng.integers(0, span, n_orders - 1)) + [last]
        for date in dates:
            invoice += 1
            for _ in range(int(rng.integers(items_rng[0], items_rng[1] + 1))):
                code, desc, price = PRODUCTS[rng.integers(len(PRODUCTS))]
                rows.append({
                    "InvoiceNo": str(invoice), "StockCode": code, "Description": desc,
                    "Quantity": int(rng.integers(1, 4)),
                    "InvoiceDate": date + timedelta(minutes=int(rng.integers(480, 1260))),
                    "UnitPrice": round(price * price_mult * rng.uniform(0.9, 1.1), 2),
                    "CustomerID": 10000 + cust, "Country": province,
                })
            if rng.random() < 0.03:  # some returns, as in real shop data
                r = rows[-1].copy()
                r["InvoiceNo"] = "C" + r["InvoiceNo"]
                r["Quantity"] = -r["Quantity"]
                rows.append(r)
    df = pd.DataFrame(rows)
    # a few rows with no customer ID, as in real data
    df.loc[df.sample(frac=0.01, random_state=seed).index, "CustomerID"] = np.nan
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--customers", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/transactions.csv")
    a = ap.parse_args()
    df = generate(a.customers, a.seed)
    df.to_csv(a.out, index=False)
    print(f"Wrote {len(df):,} rows for {a.customers:,} customers to {a.out}")


if __name__ == "__main__":
    main()
