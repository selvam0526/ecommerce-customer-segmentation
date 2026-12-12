"""E-commerce Customer Segmentation and Repeat-Purchase Prediction: Streamlit app.

Run locally:   streamlit run app.py
Pages:         1) Dashboard   2) Customer lookup   3) Upload and score
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.features import clean_transactions, read_transactions_csv, REQUIRED_COLUMNS
from src.predict import (
    DEVELOPING,
    HIGHER_VALUE,
    LOWER_ENGAGEMENT,
    MODEL_DIR,
    load_models,
    score_customers,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SAMPLE_FILE = DATA_DIR / "sample_transactions.csv"

SEGMENT_COLORS = {HIGHER_VALUE: "#1AA6A0", LOWER_ENGAGEMENT: "#F26B5B", DEVELOPING: "#F2B134"}
PAGES = ["Dashboard", "Customer lookup", "Upload and score"]

st.set_page_config(page_title="Customer Segmentation & Repeat-Purchase Prediction", page_icon="🛒", layout="wide")


# --------------------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_models():
    return load_models()


@st.cache_data(show_spinner=False)
def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    return json.loads((MODEL_DIR / "package_metadata.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Reading and cleaning the transactions...")
def prepare_upload(file_bytes: bytes):
    raw = read_transactions_csv(file_bytes)
    return clean_transactions(raw)


@st.cache_data(show_spinner="Scoring customers...")
def score_upload(file_bytes: bytes, as_of_iso: str) -> pd.DataFrame:
    sales, _ = prepare_upload(file_bytes)
    repeat_bundle, segment_bundle = get_models()
    return score_customers(sales, repeat_bundle, segment_bundle, as_of_date=as_of_iso)


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def fmt_int(value) -> str:
    return "n/a" if pd.isna(value) else f"{value:,.0f}"


def fmt_pct(value) -> str:
    return "n/a" if pd.isna(value) else f"{value:.1f}%"


def style_fig(fig, height: int = 360):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    return fig


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


# --------------------------------------------------------------------------------------
# Page 1: Dashboard
# --------------------------------------------------------------------------------------
def page_dashboard() -> None:
    st.title("🛒 E-commerce Customer Segmentation & Repeat-Purchase Prediction")
    st.caption(
        "Results of the notebook project on the UCI Online Retail data (1 Dec 2010 - 9 Dec 2011): "
        "customer segments from K-Means and a 90-day repeat-purchase model."
    )

    scores = load_table("customer_scores.csv")
    seg = load_table("segment_summary.csv")
    metrics = load_table("final_test_metrics.csv").iloc[0]
    meta = load_metadata()

    high = seg.loc[seg["CustomerSegment"] == HIGHER_VALUE].iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Customers analysed", fmt_int(len(scores)))
    c2.metric("Higher-value customers", fmt_pct(high["CustomerSharePct"]))
    c3.metric("Their share of net sales", fmt_pct(high["NetSalesAfterCreditsSharePct"]))
    c4.metric("Test ROC-AUC", f"{metrics['ROC_AUC']:.3f}")
    c5.metric("Test F1", f"{metrics['F1']:.3f}")

    st.subheader("Customer segments")
    left, right = st.columns([1.1, 1])
    with left:
        share = seg.melt(
            id_vars="CustomerSegment",
            value_vars=["CustomerSharePct", "NetSalesAfterCreditsSharePct"],
            var_name="Measure",
            value_name="Percent",
        )
        share["Measure"] = share["Measure"].map(
            {"CustomerSharePct": "Share of customers", "NetSalesAfterCreditsSharePct": "Share of net sales"}
        )
        fig = px.bar(
            share, x="CustomerSegment", y="Percent", color="Measure", barmode="group", text_auto=".1f",
            color_discrete_sequence=["#5B7DB1", "#1AA6A0"], title="Customers vs sales by segment (%)",
        )
        fig.update_xaxes(title="")
        fig.update_yaxes(title="Percent")
        st.plotly_chart(style_fig(fig))
    with right:
        profile = seg.set_index("CustomerSegment")[
            ["CustomerCount", "MedianRecencyDays", "MedianFrequency", "MedianGrossMonetary",
             "MedianAverageOrderValue", "MedianProductDiversity", "MedianCustomerTenureDays"]
        ].T
        profile.index = ["Customers", "Median recency (days)", "Median orders", "Median spend",
                         "Median order value", "Median distinct products", "Median tenure (days)"]
        st.markdown("**Segment profile (medians)**")
        st.dataframe(profile.round(1))

    rec = load_table("segment_business_recommendations.csv")
    with st.expander("Business recommendations by segment", expanded=True):
        for _, row in rec.iterrows():
            st.markdown(f"**{row['CustomerSegment']}**")
            st.markdown(f"- *Marketing:* {row['MarketingRecommendation']}")
            st.markdown(f"- *Inventory:* {row['InventoryRecommendation']}")

    st.subheader("Sales trends")
    left, right = st.columns(2)
    with left:
        monthly = load_table("monthly_revenue.csv")
        fig = px.line(monthly, x="Month", y="Revenue", markers=True, title="Monthly revenue (known customers)")
        fig.update_traces(line_color="#1AA6A0")
        st.plotly_chart(style_fig(fig))
        st.caption("December 2011 is a partial month (data ends 9 Dec 2011).")
    with right:
        country = load_table("country_revenue.csv").head(10).sort_values("Revenue")
        fig = px.bar(country, x="Revenue", y="Country", orientation="h", title="Top 10 countries by revenue")
        fig.update_traces(marker_color="#5B7DB1")
        st.plotly_chart(style_fig(fig))

    st.subheader("Top products by segment")
    products = load_table("segment_product_demand.csv")
    chosen = st.selectbox("Segment", sorted(products["CustomerSegment"].unique()), key="product_segment")
    view = products.loc[products["CustomerSegment"] == chosen].sort_values("SalesRevenue", ascending=False).head(10)
    st.dataframe(view[["StockCode", "Description", "UnitsSold", "SalesRevenue", "CustomerCount", "InvoiceCount"]], hide_index=True)
    st.caption(
        "Lines bought by only one or two customers can reflect unusual bulk orders. "
        "Use these rankings as a demand signal, not as a stocking instruction."
    )

    st.subheader("Repeat-purchase model (next 90 days)")
    left, right = st.columns([1, 1.2])
    with left:
        table = pd.DataFrame(
            {
                "Metric": ["Model", "Test snapshot", "ROC-AUC", "Average precision", "F1", "Precision", "Recall",
                           "Accuracy", "Brier score", "Decision threshold"],
                "Value": [metrics["Model"], metrics["TestSnapshot"], f"{metrics['ROC_AUC']:.3f}",
                          f"{metrics['AveragePrecision']:.3f}", f"{metrics['F1']:.3f}", f"{metrics['Precision']:.3f}",
                          f"{metrics['Recall']:.3f}", f"{metrics['Accuracy']:.3f}", f"{metrics['BrierScore']:.3f}",
                          f"{metrics['Threshold']:.3f}"],
            }
        )
        st.dataframe(table, hide_index=True)
    with right:
        importance = load_table("feature_importance.csv").sort_values("AbsoluteImportance")
        fig = px.bar(importance, x="AbsoluteImportance", y="Feature", orientation="h", title="Feature importance")
        fig.update_traces(marker_color="#F2B134")
        fig.update_xaxes(title="Importance")
        fig.update_yaxes(title="")
        st.plotly_chart(style_fig(fig, 380))
    st.info(
        "Performance is moderate (ROC-AUC about 0.74) and the model is trained on a single retailer's "
        "one-year history, so treat the probabilities as a ranking aid and validate them before any "
        f"production use. Model: {meta.get('repeat_purchase_model', 'n/a')}, scikit-learn {meta.get('scikit_learn_version', 'n/a')}."
    )


# --------------------------------------------------------------------------------------
# Page 2: Customer lookup
# --------------------------------------------------------------------------------------
def page_lookup() -> None:
    st.title("🔎 Customer lookup")
    scores = load_table("customer_scores.csv")
    as_of = scores["AsOfDate"].iloc[0]
    st.caption(f"Scores for every known customer in the project data, as of {as_of}. The outlook covers the 90 days after that date.")

    ids = scores["CustomerID"].astype(int).tolist()
    customer_id = st.selectbox("CustomerID (type to search)", ids, index=0)
    row = scores.loc[scores["CustomerID"] == customer_id].iloc[0]

    medians = scores.loc[scores["CustomerSegment"] == row["CustomerSegment"]].median(numeric_only=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"### Customer {customer_id}")
        st.markdown(f"**Segment:** {row['CustomerSegment']}")
        st.markdown(f"**Country:** {row['Country']}")
    with right:
        probability = row["RepeatProbability90D"]
        if pd.isna(probability):
            st.warning("This customer has no positive-value invoice, so no repeat-purchase score is available.")
        else:
            st.metric("Chance of buying again within 90 days", f"{probability:.1%}")
            st.progress(float(np.clip(probability, 0, 1)))
            st.markdown(f"**Outlook:** {row['RepeatOutlook']}")

    st.markdown("#### Customer profile versus their segment median")
    cols = st.columns(6)
    items = [
        ("Days since last order", "RecencyDays"),
        ("Orders", "Frequency"),
        ("Total spend", "Monetary"),
        ("Average order value", "AverageOrderValue"),
        ("Distinct products", "ProductDiversity"),
        ("Days as customer", "CustomerTenureDays"),
    ]
    for col, (label, key) in zip(cols, items):
        col.metric(label, fmt_int(row[key]), delta=f"segment median {medians[key]:,.0f}", delta_color="off")

    with st.expander("Browse and download all scored customers"):
        options = st.multiselect(
            "Filter by segment", sorted(scores["CustomerSegment"].unique()), default=[], key="browse_segments"
        )
        view = scores if not options else scores.loc[scores["CustomerSegment"].isin(options)]
        view = view.sort_values("RepeatProbability90D", ascending=False)
        st.dataframe(view, hide_index=True)
        st.download_button("Download this table (CSV)", csv_bytes(view), "customer_scores.csv", "text/csv")


# --------------------------------------------------------------------------------------
# Page 3: Upload and score
# --------------------------------------------------------------------------------------
def page_upload() -> None:
    st.title("📤 Upload and score")
    st.write(
        "Score your own transactions. The app cleans the data, builds the same features as the notebook, "
        "assigns each customer to a segment and estimates the chance of a repeat purchase in the next 90 days."
    )
    with st.expander("Expected file format"):
        st.markdown(
            "A CSV with one row per invoice line and these columns: "
            "`InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country`. "
            f"Required: `{', '.join(REQUIRED_COLUMNS)}`. Dates look like `12/1/2010 8:26` (month/day/year hour:minute). "
            "Rows without a CustomerID, cancellations (InvoiceNo starting with C) and returns are kept out of scoring."
        )

    source = st.radio("Data source", ["Use the bundled sample file", "Upload my own CSV"], horizontal=True)
    file_bytes = None
    if source == "Use the bundled sample file":
        if SAMPLE_FILE.exists():
            file_bytes = SAMPLE_FILE.read_bytes()
            st.caption("Sample: all transactions of 200 randomly chosen customers plus 300 rows without a CustomerID.")
        else:
            st.error("The sample file data/sample_transactions.csv is missing.")
    else:
        uploaded = st.file_uploader("Transactions CSV", type=["csv"])
        if uploaded is not None:
            file_bytes = uploaded.getvalue()

    if file_bytes is None:
        st.info("Choose a data source to continue.")
        return

    try:
        sales, summary = prepare_upload(file_bytes)
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # noqa: BLE001 - show a friendly message instead of a stack trace
        st.error(f"The file could not be processed: {exc}")
        return

    st.subheader("Data check")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows in file", fmt_int(summary["rows_in_file"]))
    c2.metric("Rows used", fmt_int(summary["rows_used_for_customers"]))
    c3.metric("Customers", fmt_int(summary["customers"]))
    c4.metric("Rows without CustomerID", fmt_int(summary["rows_missing_customer_id"]))
    st.caption(
        f"Sales from {summary['first_date']:%d %b %Y} to {summary['last_date']:%d %b %Y}. "
        f"Cancellation rows: {summary['rows_cancellation_invoices']:,}; rows with unreadable dates: {summary['rows_invalid_dates']:,}."
    )

    first_day = summary["first_date"].date()
    last_day = summary["last_date"].date()
    as_of = st.date_input(
        "As-of date (scores use only purchases up to this day; the outlook covers the next 90 days)",
        value=last_day, min_value=first_day, max_value=last_day,
    )

    try:
        scored = score_upload(file_bytes, pd.Timestamp(as_of).date().isoformat())
    except ValueError as exc:
        st.error(str(exc))
        return

    st.subheader("Results")
    probability = scored["RepeatProbability90D"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers scored", fmt_int(len(scored)))
    k2.metric("Higher-value customers", fmt_int((scored["CustomerSegment"] == HIGHER_VALUE).sum()))
    k3.metric("Likely to buy again", fmt_int((scored["RepeatOutlook"] == "Likely to buy again").sum()))
    k4.metric("Average repeat probability", "n/a" if probability.notna().sum() == 0 else f"{probability.mean():.1%}")

    left, right = st.columns(2)
    with left:
        counts = scored["CustomerSegment"].value_counts().rename_axis("Segment").reset_index(name="Customers")
        fig = px.pie(counts, names="Segment", values="Customers", hole=0.45, color="Segment",
                     color_discrete_map=SEGMENT_COLORS, title="Customers by segment")
        st.plotly_chart(style_fig(fig))
    with right:
        scored_only = scored.dropna(subset=["RepeatProbability90D"])
        if scored_only.empty:
            st.info("No customer has a positive-value invoice, so no probabilities are available.")
        else:
            fig = px.histogram(scored_only, x="RepeatProbability90D", color="CustomerSegment", nbins=25,
                               color_discrete_map=SEGMENT_COLORS, title="Distribution of repeat probability")
            fig.update_xaxes(title="Probability of repeat purchase in 90 days")
            st.plotly_chart(style_fig(fig))

    st.dataframe(scored.sort_values("RepeatProbability90D", ascending=False), hide_index=True)
    st.download_button("Download scored customers (CSV)", csv_bytes(scored), "scored_customers.csv", "text/csv")


# --------------------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------------------
def main() -> None:
    with st.sidebar:
        st.header("Navigation")
        page = st.radio("Go to", PAGES, label_visibility="collapsed")
        st.divider()
        st.caption(
            "Segments: K-Means on log-scaled RFM features.\n\n"
            "Repeat model: gradient boosting trained on point-in-time snapshots (leakage-safe)."
        )
        st.caption("Source notebook: notebooks/Ecommerce_Customer_Segmentation_Complete_Project_.ipynb")

    try:
        get_models()
    except Exception as exc:  # noqa: BLE001
        st.error(f"The model files could not be loaded: {exc}")
        st.stop()

    if page == "Dashboard":
        page_dashboard()
    elif page == "Customer lookup":
        page_lookup()
    else:
        page_upload()


main()
