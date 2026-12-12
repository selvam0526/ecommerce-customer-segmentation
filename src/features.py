"""Data cleaning and feature engineering.

The logic in this module mirrors the notebook exactly:

* ``clean_transactions``            -> Part 2 (flag, do not delete; build the customer-sales table)
* ``build_segmentation_features``   -> Part 4 (RFM-style customer table used for K-Means)
* ``prepare_invoice_data`` and
  ``build_snapshot_features``       -> Part 7 (leakage-safe, point-in-time features for the
                                       90-day repeat-purchase model)

Nothing here depends on Streamlit, so it can also be imported from notebooks or scripts.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd

# --------------------------------------------------------------------------------------
# Constants (identical to the notebook)
# --------------------------------------------------------------------------------------
REQUIRED_COLUMNS = ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"]
OPTIONAL_COLUMNS = ["Description", "Country"]
DATE_FORMAT = "%m/%d/%Y %H:%M"
HORIZON_DAYS = 90

SEGMENT_FEATURES = [
    "RecencyDays",
    "Frequency",
    "Monetary",
    "AverageOrderValue",
    "ProductDiversity",
    "CustomerTenureDays",
]

REPEAT_FEATURES = [
    "RecencyDays",
    "Frequency",
    "Monetary",
    "AverageOrderValue",
    "TotalQuantity",
    "ProductDiversity",
    "TransactionLineCount",
    "PurchaseDays",
    "CustomerTenureDays",
    "ObservedPurchaseSpanDays",
    "AveragePurchaseIntervalDays",
]

CSVSource = Union[str, Path, bytes, bytearray, io.IOBase, Any]


# --------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------
def read_transactions_csv(source: CSVSource) -> pd.DataFrame:
    """Read a raw transactions CSV from a path, bytes or a file-like object.

    The original data set contains characters that UTF-8 cannot decode, so the reader tries
    UTF-8 first and falls back to Latin-1 (the encoding the notebook uses).
    """
    if isinstance(source, (str, Path)):
        raw = Path(source).read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
    elif hasattr(source, "read"):
        raw = source.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
    else:
        raise TypeError("source must be a file path, bytes or a file-like object.")

    if not raw or not raw.strip():
        raise ValueError("The uploaded file is empty.")

    dtype = {"InvoiceNo": str, "StockCode": str}
    for encoding in ("utf-8-sig", "latin1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding, dtype=dtype)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded file has no rows or columns.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"The file could not be read as a CSV: {exc}") from exc
    raise ValueError("The file could not be decoded as UTF-8 or Latin-1 text.")


# --------------------------------------------------------------------------------------
# Part 2: cleaning
# --------------------------------------------------------------------------------------
def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse ``InvoiceDate`` with the notebook format, falling back to general parsing."""
    parsed = pd.to_datetime(series, format=DATE_FORMAT, errors="coerce")
    if len(parsed) and parsed.isna().mean() > 0.05:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fallback = pd.to_datetime(series, errors="coerce")
        if fallback.notna().sum() > parsed.notna().sum():
            parsed = fallback
    return parsed


def clean_transactions(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Return the customer-level sales table and a data-quality summary.

    Follows Part 2 of the notebook: rows are classified with flags instead of being deleted.
    The returned ``customer_sales`` table holds positive-quantity, non-cancelled sales that
    have a known ``CustomerID``.
    """
    if not isinstance(df_raw, pd.DataFrame):
        raise TypeError("df_raw must be a pandas DataFrame.")
    missing = [c for c in REQUIRED_COLUMNS if c not in df_raw.columns]
    if missing:
        raise ValueError(
            "The file is missing required column(s): "
            + ", ".join(missing)
            + ". Expected columns: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, "
            "UnitPrice, CustomerID, Country."
        )
    if df_raw.empty:
        raise ValueError("The file contains a header but no transaction rows.")

    keep = REQUIRED_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in df_raw.columns]
    df = df_raw.loc[:, keep].copy()
    if "Country" not in df.columns:
        df["Country"] = pd.NA

    for column in ["InvoiceNo", "StockCode", "Country"]:
        df[column] = df[column].astype("string").str.strip()

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    customer_numeric = pd.to_numeric(df["CustomerID"], errors="coerce")
    non_integer = customer_numeric.notna() & (customer_numeric % 1 != 0)
    customer_numeric = customer_numeric.mask(non_integer)
    df["CustomerID"] = customer_numeric.astype("Int64")
    df["InvoiceDate"] = _parse_dates(df["InvoiceDate"])

    is_cancellation = df["InvoiceNo"].str.upper().str.startswith("C", na=False).astype(bool)
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

    valid_core = (
        df["InvoiceDate"].notna()
        & df["Quantity"].notna()
        & df["UnitPrice"].notna()
        & df["TotalAmount"].notna()
    )
    sales_mask = (
        valid_core
        & df["InvoiceNo"].notna()
        & ~is_cancellation
        & df["Quantity"].gt(0)
        & df["UnitPrice"].ge(0)
    )

    sales_all = df.loc[sales_mask]
    customer_sales = sales_all.loc[sales_all["CustomerID"].notna()].copy()
    customer_sales["CustomerID"] = customer_sales["CustomerID"].astype("int64")
    customer_sales = customer_sales[
        ["CustomerID", "InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice", "TotalAmount", "Country"]
    ].reset_index(drop=True)

    summary: Dict[str, Any] = {
        "rows_in_file": int(len(df_raw)),
        "rows_missing_customer_id": int(df["CustomerID"].isna().sum()),
        "rows_cancellation_invoices": int(is_cancellation.sum()),
        "rows_negative_quantity": int(df["Quantity"].lt(0).sum()),
        "rows_zero_or_negative_price": int(df["UnitPrice"].le(0).sum()),
        "rows_invalid_dates": int(df["InvoiceDate"].isna().sum()),
        "rows_used_for_customers": int(len(customer_sales)),
        "customers": int(customer_sales["CustomerID"].nunique()),
        "first_date": customer_sales["InvoiceDate"].min() if len(customer_sales) else None,
        "last_date": customer_sales["InvoiceDate"].max() if len(customer_sales) else None,
    }
    if customer_sales.empty:
        raise ValueError(
            "No usable customer sales were found. Rows need a CustomerID, a positive Quantity, "
            "a non-negative UnitPrice, a valid InvoiceDate and a non-cancelled InvoiceNo."
        )
    return customer_sales, summary


def resolve_as_of_date(customer_sales: pd.DataFrame, as_of_date: Optional[Any] = None) -> pd.Timestamp:
    """Return the as-of (snapshot) day: the last observed sale day unless one is given."""
    if customer_sales.empty:
        raise ValueError("No customer sales are available.")
    first_day = customer_sales["InvoiceDate"].min().normalize()
    last_day = customer_sales["InvoiceDate"].max().normalize()
    if as_of_date is None:
        return last_day
    as_of = pd.Timestamp(as_of_date).normalize()
    if as_of < first_day:
        raise ValueError(f"The as-of date {as_of.date()} is before the first sale ({first_day.date()}).")
    return as_of


# --------------------------------------------------------------------------------------
# Part 4: segmentation features
# --------------------------------------------------------------------------------------
def _most_common(values: pd.Series) -> str:
    mode = values.dropna().mode()
    return str(mode.iloc[0]) if not mode.empty else "Unknown"


def build_segmentation_features(customer_sales: pd.DataFrame, as_of_date: Optional[Any] = None) -> pd.DataFrame:
    """One row per customer with the six K-Means features (Part 4.2 of the notebook).

    The snapshot date is the day after the as-of date, exactly as in the notebook.
    """
    as_of = resolve_as_of_date(customer_sales, as_of_date)
    snapshot_date = as_of + pd.Timedelta(days=1)
    sales = customer_sales.loc[customer_sales["InvoiceDate"].dt.normalize() <= as_of]
    if sales.empty:
        raise ValueError("No sales exist on or before the as-of date.")

    features = (
        sales.groupby("CustomerID", observed=True)
        .agg(
            FirstPurchaseDate=("InvoiceDate", "min"),
            LastPurchaseDate=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalAmount", "sum"),
            ProductDiversity=("StockCode", "nunique"),
            Country=("Country", _most_common),
        )
    )
    features["RecencyDays"] = (snapshot_date - features["LastPurchaseDate"].dt.normalize()).dt.days
    features["CustomerTenureDays"] = (snapshot_date - features["FirstPurchaseDate"].dt.normalize()).dt.days
    features["AverageOrderValue"] = features["Monetary"] / features["Frequency"]
    features = features.reset_index()
    return features[
        ["CustomerID", "Country"] + SEGMENT_FEATURES + ["FirstPurchaseDate", "LastPurchaseDate"]
    ]


# --------------------------------------------------------------------------------------
# Part 7: repeat-purchase features
# --------------------------------------------------------------------------------------
def prepare_invoice_data(customer_sales: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales lines to qualifying invoices (Part 7.1 of the notebook)."""
    transactions = customer_sales[["CustomerID", "InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "TotalAmount"]]
    invoice_data = (
        transactions.groupby(["CustomerID", "InvoiceNo"], as_index=False)
        .agg(
            InvoiceDate=("InvoiceDate", "min"),
            InvoiceValue=("TotalAmount", "sum"),
            InvoiceQuantity=("Quantity", "sum"),
            StockCodes=("StockCode", lambda v: set(v.dropna().astype(str))),
            LineCount=("InvoiceNo", "size"),
        )
    )
    invoice_data = invoice_data.loc[invoice_data["InvoiceValue"] > 0].copy()
    invoice_data["InvoiceDay"] = invoice_data["InvoiceDate"].dt.normalize()
    invoice_data = invoice_data.sort_values(["CustomerID", "InvoiceDate", "InvoiceNo"]).reset_index(drop=True)
    return invoice_data


def build_snapshot_features(
    invoice_data: pd.DataFrame,
    as_of_date: Any,
    horizon_days: int = HORIZON_DAYS,
    include_outcome: bool = False,
) -> pd.DataFrame:
    """Point-in-time features for the repeat-purchase model (Part 7.2 of the notebook).

    Only invoices on or before ``as_of_date`` are used. When ``include_outcome`` is True the
    90-day label ``RepeatPurchase90D`` is added (useful for back-testing only).
    """
    snapshot_date = pd.Timestamp(as_of_date).normalize()
    history = invoice_data.loc[invoice_data["InvoiceDay"] <= snapshot_date].copy()
    if history.empty:
        raise ValueError(f"No historical purchases exist on or before {snapshot_date.date()}.")

    features = history.groupby("CustomerID", sort=False).agg(
        FirstPurchaseDate=("InvoiceDate", "min"),
        LastPurchaseDate=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("InvoiceValue", "sum"),
        TotalQuantity=("InvoiceQuantity", "sum"),
        ProductDiversity=("StockCodes", lambda v: len(set().union(*v))),
        TransactionLineCount=("LineCount", "sum"),
        PurchaseDays=("InvoiceDay", "nunique"),
    )
    features["RecencyDays"] = (snapshot_date - features["LastPurchaseDate"].dt.normalize()).dt.days
    features["CustomerTenureDays"] = (snapshot_date - features["FirstPurchaseDate"].dt.normalize()).dt.days
    features["ObservedPurchaseSpanDays"] = (
        features["LastPurchaseDate"].dt.normalize() - features["FirstPurchaseDate"].dt.normalize()
    ).dt.days
    features["AverageOrderValue"] = features["Monetary"] / features["Frequency"]

    ordered = history.sort_values(["CustomerID", "InvoiceDate"])
    gaps = ordered.groupby("CustomerID")["InvoiceDay"].diff().dt.days
    features["AveragePurchaseIntervalDays"] = gaps.groupby(ordered["CustomerID"]).mean()

    if include_outcome:
        horizon_end = snapshot_date + pd.Timedelta(days=horizon_days)
        future = invoice_data.loc[
            (invoice_data["InvoiceDay"] > snapshot_date) & (invoice_data["InvoiceDay"] <= horizon_end)
        ]
        future_counts = future.groupby("CustomerID")["InvoiceNo"].nunique()
        features["RepeatPurchase90D"] = (
            features.index.to_series().map(future_counts).fillna(0).gt(0).astype("int8").values
        )

    features["SnapshotDate"] = snapshot_date
    features = features.reset_index()
    return features
