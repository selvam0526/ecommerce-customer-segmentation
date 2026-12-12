"""Build the small data files the Streamlit app ships with.

Usage (run from the project root, with the full data set available locally):

    python scripts/prepare_artifacts.py --data data/data.csv
    python scripts/prepare_artifacts.py --data data/data.csv --notebook-outputs path/to/outputs

The full 45 MB ``data.csv`` is NOT needed to run the app; it is only needed to regenerate these files.
``--notebook-outputs`` optionally copies the result tables produced by the notebook (its ``outputs`` folder).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import clean_transactions, read_transactions_csv  # noqa: E402
from src.predict import load_models, score_customers  # noqa: E402

DATA_DIR = ROOT / "data"
NOTEBOOK_TABLES = {
    "part6_profiling/segment_summary.csv": "segment_summary.csv",
    "part6_profiling/segment_business_recommendations.csv": "segment_business_recommendations.csv",
    "part6_profiling/segment_product_demand.csv": "segment_product_demand.csv",
    "part7_prediction/final_test_metrics.csv": "final_test_metrics.csv",
    "part7_prediction/feature_importance.csv": "feature_importance.csv",
    "part8_evaluation/validation_threshold_analysis.csv": "validation_threshold_analysis.csv",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(DATA_DIR / "data.csv"), help="Path to the full raw data.csv")
    parser.add_argument("--notebook-outputs", default=None, help="Notebook 'outputs' folder to copy result tables from")
    parser.add_argument("--sample-customers", type=int, default=200, help="Customers kept in the sample file")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        sys.exit(f"Data file not found: {data_path}")
    DATA_DIR.mkdir(exist_ok=True)

    raw = read_transactions_csv(data_path)
    sales, summary = clean_transactions(raw)
    print("Loaded", f"{summary['rows_in_file']:,}", "rows;", f"{summary['customers']:,}", "customers")

    # 1) Customer scores at the end of the data set
    repeat_bundle, segment_bundle = load_models()
    scores = score_customers(sales, repeat_bundle, segment_bundle)
    scores.to_csv(DATA_DIR / "customer_scores.csv", index=False)
    print("customer_scores.csv:", scores.shape)

    # 2) Monthly revenue and country revenue (known customers, Part 3 of the notebook)
    monthly = (
        sales.assign(Month=sales["InvoiceDate"].dt.to_period("M").dt.to_timestamp())
        .groupby("Month")
        .agg(Revenue=("TotalAmount", "sum"), Invoices=("InvoiceNo", "nunique"), Customers=("CustomerID", "nunique"))
        .reset_index()
    )
    monthly["Month"] = monthly["Month"].dt.strftime("%Y-%m")
    monthly.to_csv(DATA_DIR / "monthly_revenue.csv", index=False)

    country = (
        sales.groupby("Country")
        .agg(Revenue=("TotalAmount", "sum"), Customers=("CustomerID", "nunique"), Invoices=("InvoiceNo", "nunique"))
        .sort_values("Revenue", ascending=False)
        .reset_index()
    )
    country["RevenueSharePct"] = country["Revenue"] / country["Revenue"].sum() * 100
    country.to_csv(DATA_DIR / "country_revenue.csv", index=False)

    # 3) Small, reproducible sample of RAW rows for the upload page (original column format)
    chosen = sales["CustomerID"].drop_duplicates().sample(n=min(args.sample_customers, sales["CustomerID"].nunique()), random_state=42)
    customer_ids = set(chosen.astype(float))
    ids_numeric = pd.to_numeric(raw["CustomerID"], errors="coerce")
    sample_rows = raw.loc[ids_numeric.isin(customer_ids)]
    unidentified = raw.loc[ids_numeric.isna()].sample(n=300, random_state=42)
    sample = pd.concat([sample_rows, unidentified]).sort_index()
    sample.to_csv(DATA_DIR / "sample_transactions.csv", index=False, encoding="utf-8")
    print("sample_transactions.csv:", sample.shape)

    # 4) Optional: result tables from the notebook run
    if args.notebook_outputs:
        out = Path(args.notebook_outputs)
        for source, target in NOTEBOOK_TABLES.items():
            if (out / source).exists():
                shutil.copy(out / source, DATA_DIR / target)
                print("copied", target)
            else:
                print("missing in notebook outputs:", source)
    print("Done.")


if __name__ == "__main__":
    main()
