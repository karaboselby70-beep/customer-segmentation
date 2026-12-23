# Customer Segmentation with RFM and K-Means

![tests](https://github.com/karaboselby70-beep/customer-segmentation/actions/workflows/tests.yml/badge.svg)

Groups an online shop's customers by how they buy, so the business knows who to reward, who to win back and who not to spend marketing money on.

The pipeline turns raw transactions into **RFM features** (Recency, Frequency, Monetary), clusters them with **K-Means**, picks the number of clusters with the **silhouette score**, names each segment in business terms and suggests an action for it. Results show in a **Streamlit dashboard**.

![Dashboard](docs/dashboard.png)

*The Streamlit dashboard on the sample data.*

![Customers by segment](docs/segments_scatter.png)

## Results on the sample data

1,498 customers, 5 segments, silhouette score 0.57.

| Segment | Customers | Days since last order | Orders | Avg spend | Share of revenue | Suggested action |
|---|---:|---:|---:|---:|---:|---|
| Champions | 132 | 10 | 27.1 | R 147,396 | 56.6% | Reward them: early access, loyalty perks, reviews |
| Loyal Customers | 323 | 25 | 12.8 | R 25,759 | 24.2% | Upsell bundles, loyalty programme |
| At Risk | 243 | 169 | 10.1 | R 22,352 | 15.8% | Win-back campaign before they leave |
| New Customers | 292 | 20 | 1.9 | R 1,814 | 1.5% | Onboarding emails, second-order discount |
| Hibernating | 508 | 278 | 1.9 | R 1,304 | 1.9% | Low-cost reactivation only |

**Insight:** 9% of customers (Champions) bring in 57% of revenue, and the At Risk group still holds 16% of revenue, so a win-back campaign there is worth the most.

![Revenue share](docs/revenue_share.png)

## Quick start

```bash
git clone https://github.com/karaboselby70-beep/customer-segmentation.git
cd customer-segmentation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# 1. Create the sample data (74,000 transactions)
PYTHONPATH=src python -m segmentation.generate_data

# 2. Run the segmentation from the command line
PYTHONPATH=src python -m segmentation.cli data/transactions.csv

# 3. Or open the dashboard
streamlit run app.py

# Tests
pytest -q
```

On Windows PowerShell, run `$env:PYTHONPATH="src"` before the `python -m` commands.

### Using real data

The sample file uses the same columns as the public [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (`InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country`). Download it, then:

```bash
PYTHONPATH=src python -m segmentation.cli "Online Retail.xlsx"
```

or upload it in the dashboard's sidebar.

## How it works

1. **Clean** (`pipeline.clean`): drop rows without a customer ID, cancelled invoices (numbers starting with "C") and zero or negative quantities.
2. **RFM features** (`pipeline.rfm`): for each customer, days since their last order, number of orders and total spend.
3. **Scale** (`pipeline.scale`): RFM values are very skewed (a few customers spend 100 times more), so they are log-transformed and standardised. Without this, K-Means would cluster on spend alone.
4. **Choose k** (`pipeline.evaluate_k`): run K-Means for k = 2 to 8 and keep the k with the highest silhouette score. The elbow plot is shown too.
5. **Cluster and name** (`pipeline.segment`, `name_segments`): each cluster is compared with the median of all clusters and named Champions, Loyal, New, At Risk or Hibernating, with a suggested marketing action.

![Choosing k](docs/choosing_k.png)

## About the sample data

`segmentation/generate_data.py` creates a **synthetic** South African online shop (prices in rand, orders across the nine provinces) from five hidden customer types, plus realistic mess: returns and rows with no customer ID. The model is never told the hidden types, which makes it a fair check: K-Means found all five. It's seeded, so everyone gets the same file.

## Project structure

```
customer-segmentation/
├── app.py                          # Streamlit dashboard
├── src/segmentation/
│   ├── generate_data.py            # synthetic transactions (UCI column format)
│   ├── pipeline.py                 # clean → RFM → scale → choose k → cluster → name
│   └── cli.py                      # command line, writes CSV results
├── tests/                          # pytest: cleaning, RFM by hand, clustering, dashboard
├── scripts/make_docs_images.py     # rebuilds the charts in docs/
└── .github/workflows/tests.yml     # CI on every push
```

## Tech

Python, pandas, scikit-learn (KMeans, StandardScaler, silhouette_score), matplotlib, Streamlit, pytest, GitHub Actions.

## Author

**Karabo Selby Motsheudi**, IT graduate (Diploma in IT in Software Development, The IIE Rosebank College)
[LinkedIn](https://www.linkedin.com/in/karabo-selby-motsheudi) · [GitHub](https://github.com/karaboselby70-beep)

License: MIT
