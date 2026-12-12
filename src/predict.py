"""Model loading and customer scoring (segment + 90-day repeat-purchase probability)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from .features import (
    build_segmentation_features,
    build_snapshot_features,
    prepare_invoice_data,
    resolve_as_of_date,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
REPEAT_MODEL_FILE = "repeat_purchase_model.joblib"
SEGMENT_MODEL_FILE = "customer_segmentation_pipeline.joblib"

HIGHER_VALUE = "Higher-value, active repeat customers"
LOWER_ENGAGEMENT = "Lower-engagement, reactivation-priority customers"
DEVELOPING = "Developing customers"


def load_models(model_dir: Path = MODEL_DIR) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load (repeat_purchase_bundle, segmentation_bundle) from disk."""
    model_dir = Path(model_dir)
    repeat_path = model_dir / REPEAT_MODEL_FILE
    segment_path = model_dir / SEGMENT_MODEL_FILE
    for path in (repeat_path, segment_path):
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(repeat_path), joblib.load(segment_path)


def segment_label_map(segment_bundle: Dict[str, Any]) -> Dict[int, str]:
    """Name each K-Means cluster by its mean (log-scaled) Monetary centre.

    The cluster with the highest spend is the 'higher-value' segment and the lowest is the
    'lower-engagement' segment, which matches the notebook's profiling in Part 6.
    """
    pipeline = segment_bundle["pipeline"]
    names = list(segment_bundle["feature_names"])
    centres = pipeline.named_steps["kmeans"].cluster_centers_
    order = np.argsort(centres[:, names.index("Monetary")])  # ascending spend
    labels: Dict[int, str] = {}
    for rank, cluster in enumerate(order):
        if rank == len(order) - 1:
            labels[int(cluster)] = HIGHER_VALUE
        elif rank == 0:
            labels[int(cluster)] = LOWER_ENGAGEMENT
        else:
            labels[int(cluster)] = DEVELOPING
    return labels


def _check_frame(frame: pd.DataFrame, columns: list) -> pd.DataFrame:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing feature column(s): {missing}")
    data = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    if np.isinf(data.to_numpy(dtype=float)).any():
        raise ValueError("Feature values must be finite.")
    return data


def predict_segments(features: pd.DataFrame, segment_bundle: Dict[str, Any]) -> pd.DataFrame:
    """Return KMeansCluster and CustomerSegment for each row."""
    names = list(segment_bundle["feature_names"])
    data = _check_frame(features, names)
    if data.isna().any().any():
        raise ValueError("Segmentation features must not contain missing values.")
    if (data < 0).any().any():
        raise ValueError("Segmentation features must be non-negative.")
    clusters = segment_bundle["pipeline"].predict(data)
    labels = segment_label_map(segment_bundle)
    return pd.DataFrame(
        {"KMeansCluster": clusters.astype(int), "CustomerSegment": [labels[int(c)] for c in clusters]},
        index=features.index,
    )


def predict_repeat(features: pd.DataFrame, repeat_bundle: Dict[str, Any]) -> pd.DataFrame:
    """Return the 90-day repeat-purchase probability and the thresholded decision."""
    columns = list(repeat_bundle["feature_columns"])
    data = _check_frame(features, columns)
    probability = repeat_bundle["model"].predict_proba(data)[:, 1]
    threshold = float(repeat_bundle["decision_threshold"])
    return pd.DataFrame(
        {
            "RepeatProbability90D": probability,
            "PredictedRepeat90D": (probability >= threshold).astype(int),
        },
        index=features.index,
    )


def score_customers(
    customer_sales: pd.DataFrame,
    repeat_bundle: Dict[str, Any],
    segment_bundle: Dict[str, Any],
    as_of_date: Optional[Any] = None,
) -> pd.DataFrame:
    """Score every customer in a cleaned customer-sales table."""
    as_of = resolve_as_of_date(customer_sales, as_of_date)

    seg_features = build_segmentation_features(customer_sales, as_of)
    seg_pred = predict_segments(seg_features, segment_bundle)
    scored = pd.concat([seg_features.drop(columns=["FirstPurchaseDate", "LastPurchaseDate"]), seg_pred], axis=1)

    invoice_data = prepare_invoice_data(customer_sales)
    repeat_features = build_snapshot_features(invoice_data, as_of)
    repeat_pred = predict_repeat(repeat_features, repeat_bundle)
    repeat_table = pd.concat(
        [repeat_features[["CustomerID", "TotalQuantity", "PurchaseDays", "AveragePurchaseIntervalDays"]], repeat_pred],
        axis=1,
    )

    scored = scored.merge(repeat_table, on="CustomerID", how="left")
    threshold = float(repeat_bundle["decision_threshold"])
    scored["RepeatOutlook"] = np.where(
        scored["RepeatProbability90D"].isna(),
        "Not scored",
        np.where(scored["RepeatProbability90D"] >= threshold, "Likely to buy again", "Less likely to buy again"),
    )
    scored["AsOfDate"] = as_of.date().isoformat()
    columns = [
        "CustomerID", "Country", "CustomerSegment", "KMeansCluster", "RepeatProbability90D", "PredictedRepeat90D",
        "RepeatOutlook", "RecencyDays", "Frequency", "Monetary", "AverageOrderValue", "ProductDiversity",
        "CustomerTenureDays", "TotalQuantity", "PurchaseDays", "AveragePurchaseIntervalDays", "AsOfDate",
    ]
    return scored[columns].sort_values("CustomerID").reset_index(drop=True)
