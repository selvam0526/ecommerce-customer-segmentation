"""Basic regression tests. Run from the project root with:  python -m pytest -q"""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import (  # noqa: E402
    REPEAT_FEATURES, SEGMENT_FEATURES, build_segmentation_features, build_snapshot_features,
    clean_transactions, prepare_invoice_data, read_transactions_csv,
)
from src.predict import HIGHER_VALUE, LOWER_ENGAGEMENT, load_models, score_customers, segment_label_map  # noqa: E402

SAMPLE = ROOT / "data" / "sample_transactions.csv"


@pytest.fixture(scope="module")
def sales():
    return clean_transactions(read_transactions_csv(SAMPLE))[0]


@pytest.fixture(scope="module")
def bundles():
    return load_models()


def test_models_load_and_label_map(bundles):
    repeat, segment = bundles
    assert repeat["feature_columns"] == REPEAT_FEATURES
    assert list(segment["feature_names"]) == SEGMENT_FEATURES
    assert set(segment_label_map(segment).values()) == {HIGHER_VALUE, LOWER_ENGAGEMENT}


def test_cleaning_keeps_only_valid_sales(sales):
    assert (sales["Quantity"] > 0).all()
    assert (sales["UnitPrice"] >= 0).all()
    assert not sales["InvoiceNo"].str.upper().str.startswith("C").any()
    assert sales["CustomerID"].notna().all()


def test_scoring_output(sales, bundles):
    scores = score_customers(sales, *bundles)
    assert len(scores) == sales["CustomerID"].nunique()
    assert scores["CustomerID"].is_unique
    prob = scores["RepeatProbability90D"].dropna()
    assert prob.between(0, 1).all()
    assert set(scores["CustomerSegment"]) <= {HIGHER_VALUE, LOWER_ENGAGEMENT}


def test_as_of_date_changes_features(sales):
    last = sales["InvoiceDate"].max().normalize()
    early = last - pd.Timedelta(days=120)
    full = build_segmentation_features(sales)
    part = build_segmentation_features(sales, early)
    assert len(part) <= len(full)
    assert part["RecencyDays"].min() >= 1
    invoices = prepare_invoice_data(sales)
    snap = build_snapshot_features(invoices, early, include_outcome=True)
    assert set(snap["RepeatPurchase90D"].unique()) <= {0, 1}


def test_bad_inputs():
    with pytest.raises(ValueError):
        clean_transactions(pd.DataFrame({"InvoiceNo": ["1"], "Quantity": [1]}))
    with pytest.raises(ValueError):
        read_transactions_csv(b"")
    only_cancelled = pd.DataFrame({
        "InvoiceNo": ["C1"], "StockCode": ["A"], "Quantity": [-1], "InvoiceDate": ["12/1/2010 8:26"],
        "UnitPrice": [1.0], "CustomerID": [1.0],
    })
    with pytest.raises(ValueError):
        clean_transactions(only_cancelled)


def test_utf8_and_latin1_inputs():
    text = "InvoiceNo,StockCode,Description,Quantity,InvoiceDate,UnitPrice,CustomerID,Country\n" \
           "1,A,Caf\u00e9,2,12/1/2010 8:26,1.5,17850,United Kingdom\n"
    for encoding in ("utf-8", "latin1"):
        frame = read_transactions_csv(text.encode(encoding))
        sales, _ = clean_transactions(frame)
        assert len(sales) == 1
