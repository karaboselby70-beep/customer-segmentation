import pandas as pd
import pytest

from segmentation.generate_data import generate
from segmentation.pipeline import action_for, clean, name_segments, rfm, segment


@pytest.fixture(scope="module")
def data():
    return generate(n_customers=400, seed=7)


def test_clean_removes_cancellations_and_missing_customers(data):
    out = clean(data)
    assert not out["InvoiceNo"].astype(str).str.startswith("C").any()
    assert out["CustomerID"].notna().all()
    assert (out["Quantity"] > 0).all()


def test_clean_rejects_wrong_columns():
    with pytest.raises(ValueError):
        clean(pd.DataFrame({"a": [1]}))


def test_rfm_by_hand():
    df = pd.DataFrame({
        "InvoiceNo": ["1", "2", "3"], "Quantity": [1, 2, 1], "UnitPrice": [10.0, 5.0, 100.0],
        "InvoiceDate": ["2026-01-01", "2026-01-10", "2026-01-05"], "CustomerID": [1, 1, 2],
    })
    r = rfm(clean(df), snapshot=pd.Timestamp("2026-01-11"))
    assert r.loc[1].tolist() == [1, 2, 20.0]
    assert r.loc[2].tolist() == [6, 1, 100.0]


def test_segment_finds_hidden_groups(data):
    res = segment(data)
    assert 3 <= res.k <= 6
    assert res.k_scores["silhouette"].max() > 0.4
    assert "Champions" in res.profile.index
    assert len(res.customers) == clean(data)["CustomerID"].nunique()
    assert abs(res.profile["RevenueShare"].sum() - 1) < 0.01


def test_champions_spend_most(data):
    res = segment(data)
    assert res.profile["Monetary"].idxmax() == "Champions"


def test_fixed_k(data):
    assert segment(data, k=3).customers["Cluster"].nunique() == 3


def test_names_are_unique():
    prof = pd.DataFrame({"Recency": [5, 6, 300, 310], "Frequency": [20, 18, 1, 1],
                         "Monetary": [9000, 8000, 50, 40]})
    names = name_segments(prof)
    assert len(set(names.values())) == 4
    assert names[0] == "Champions"


def test_action_for_numbered_names():
    assert action_for("Hibernating 2") == action_for("Hibernating")
