python --versionfrom pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

# Keep imports local to the project so the packaged, trusted model artifacts load consistently.
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from deployment.inference import (  # noqa: E402
    REPEAT_PURCHASE_FEATURES,
    SEGMENT_FEATURES,
    predict_customer_segment,
    predict_repeat_purchase,
)

st.set_page_config(
    page_title="E-commerce Customer Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1400px;}
    [data-testid="stMetric"] {background: rgba(128,128,128,0.07); padding: 14px 16px; border-radius: 12px;}
    .small-note {font-size: 0.88rem; opacity: 0.78;}
    </style>
    """,
    unsafe_allow_html=True,
)


def project_file(*parts: str) -> Path:
    return PROJECT_DIR.joinpath(*parts)


@st.cache_data(show_spinner=False)
def load_csv(relative_path: str) -> pd.DataFrame:
    return pd.read_csv(project_file(relative_path))


def load_upload_or_sample(uploaded_file, sample_path: str) -> tuple[pd.DataFrame, str]:
    if uploaded_file is None:
        return load_csv(sample_path).copy(), "Bundled sample data"
    try:
        return pd.read_csv(uploaded_file), f"Uploaded file: {uploaded_file.name}"
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        st.stop()


def validate_columns(frame: pd.DataFrame, required: list[str], label: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        st.error(f"{label} is missing required columns: {', '.join(missing)}")
        st.info("Download the sample feature template below and use the same column names.")
        st.stop()


def csv_download_button(frame: pd.DataFrame, filename: str, label: str = "Download results as CSV") -> None:
    st.download_button(
        label=label,
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        use_container_width=False,
    )


# Read source evidence created by Phases 6, 8, and 9.
segment_summary = load_csv("phase6_outputs/segment_summary_phase6.csv")
segment_profiles = load_csv("phase6_outputs/customer_segments_profiled_phase6.csv")
test_metrics = load_csv("phase8_outputs/phase8_recalculated_test_metrics.csv")
validation_comparison = load_csv("phase8_outputs/phase8_validation_model_comparison.csv")
business_playbooks = load_csv("phase9_outputs/phase9_business_playbooks.csv")
country_summary = load_csv("phase9_outputs/phase9_country_summary.csv")

st.sidebar.title("🛍️ Customer Intelligence")
st.sidebar.caption("E-commerce Customer Segmentation & Repeat-Purchase Prediction")
page = st.sidebar.radio(
    "Navigate",
    ["Project Overview", "Customer Segmentation", "Repeat-Purchase Prediction", "Business Insights", "Model Performance", "About & Limitations"],
)
st.sidebar.divider()
st.sidebar.caption("Runs locally. Uploaded CSV files are processed by this app session and are not sent to a hosted service by this project.")

if page == "Project Overview":
    st.title("E-commerce Customer Intelligence Dashboard")
    st.write("Explore historical customer segments, score customer-level feature files, and review the repeat-purchase model evidence.")
    st.warning(
        "This project uses historical transactions ending 9 December 2011. Its outputs are analytical demonstrations, "
        "not current customer behaviour or guaranteed campaign outcomes."
    )

    total_customers = int(segment_summary["CustomerCount"].sum())
    top_segment = segment_summary.loc[segment_summary["NetSalesAfterRecordedCreditsSharePct"].idxmax()]
    m = test_metrics.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers profiled", f"{total_customers:,}")
    c2.metric("Identified segments", f"{len(segment_summary):,}")
    c3.metric("Test ROC-AUC", f"{m['ROC_AUC']:.3f}")
    c4.metric("Test F1-score", f"{m['F1']:.3f}")

    st.subheader("Customer segment snapshot")
    chart_data = segment_summary.set_index("CustomerSegment")[["CustomerSharePct", "NetSalesAfterCreditsSharePct"]]
    chart_data = chart_data.rename(columns={
        "CustomerSharePct": "Share of customers (%)",
        "NetSalesAfterCreditsSharePct": "Share of net-sales-after-credits proxy (%)",
    })
    st.bar_chart(chart_data)
    st.dataframe(
        segment_summary[["CustomerSegment", "CustomerCount", "CustomerSharePct", "MedianRecencyDays", "MedianFrequency", "NetSalesAfterCreditsSharePct"]],
        use_container_width=True,
        hide_index=True,
    )
    st.caption("The monetary contribution shown is a net-sales-after-recorded-credits proxy, not audited revenue or profit.")

    st.subheader("What this app can do")
    a, b, c = st.columns(3)
    a.markdown("**Segment customers**\n\nApply the saved K-Means pipeline to a CSV containing the six segmentation features.")
    b.markdown("**Score repeat purchase**\n\nEstimate the historical 90-day repeat-purchase probability from the 11 Phase 7 customer features.")
    c.markdown("**Review evidence**\n\nExplore historical segment profiles, model metrics, and suggested business experiments.")

elif page == "Customer Segmentation":
    st.title("Customer Segmentation")
    st.write("Apply the saved two-cluster K-Means pipeline to customer-level features engineered with the Phase 4/5 definitions.")
    st.info("Do not upload raw transaction rows. This model expects one row per customer with the six engineered features below.")
    st.code(", ".join(SEGMENT_FEATURES), language="text")

    sample_path = "deployment/sample_segmentation_features.csv"
    sample_bytes = project_file(sample_path).read_bytes()
    st.download_button("Download segmentation CSV template", sample_bytes, "sample_segmentation_features.csv", "text/csv")
    uploaded = st.file_uploader("Upload customer segmentation features (CSV)", type=["csv"], key="seg_upload")
    features, source = load_upload_or_sample(uploaded, sample_path)
    validate_columns(features, SEGMENT_FEATURES, "Segmentation file")

    st.caption(f"Input source: {source} · {len(features):,} customer rows")
    with st.expander("Preview input features"):
        st.dataframe(features.head(20), use_container_width=True, hide_index=True)

    if st.button("Assign customer segments", type="primary"):
        try:
            with st.spinner("Assigning customer segments..."):
                result = predict_customer_segment(features)
                output = pd.concat([features.reset_index(drop=True), result.drop(columns=["CustomerID"], errors="ignore").reset_index(drop=True)], axis=1)
            st.success(f"Assigned segments to {len(output):,} customer rows.")
            counts = output["CustomerSegment"].value_counts().rename_axis("Customer segment").to_frame("Customers")
            st.bar_chart(counts)
            st.dataframe(output, use_container_width=True, hide_index=True)
            csv_download_button(output, "customer_segment_predictions.csv")
        except Exception as exc:
            st.error(f"Segmentation failed: {exc}")

    st.subheader("Historical segment profiles")
    st.dataframe(
        segment_summary[["CustomerSegment", "CustomerCount", "CustomerSharePct", "MedianRecencyDays", "MedianFrequency", "MedianGrossMonetary", "NetSalesAfterCreditsSharePct"]],
        use_container_width=True,
        hide_index=True,
    )

elif page == "Repeat-Purchase Prediction":
    st.title("90-Day Repeat-Purchase Prediction")
    st.write("Score customer-level snapshots with the saved Gradient Boosting model from Phase 7.")
    st.info("Upload one row per customer snapshot. The file must contain all 11 Phase 7 features; raw transaction data is not accepted.")
    st.code(", ".join(REPEAT_PURCHASE_FEATURES), language="text")

    sample_path = "deployment/sample_repeat_purchase_features.csv"
    sample_bytes = project_file(sample_path).read_bytes()
    st.download_button("Download repeat-purchase CSV template", sample_bytes, "sample_repeat_purchase_features.csv", "text/csv")
    uploaded = st.file_uploader("Upload repeat-purchase customer features (CSV)", type=["csv"], key="repeat_upload")
    features, source = load_upload_or_sample(uploaded, sample_path)
    validate_columns(features, REPEAT_PURCHASE_FEATURES, "Repeat-purchase file")
    st.caption(f"Input source: {source} · {len(features):,} customer rows")
    with st.expander("Preview input features"):
        st.dataframe(features.head(20), use_container_width=True, hide_index=True)

    threshold = float(test_metrics.iloc[0]["Threshold"])
    st.metric("Frozen classification threshold", f"{threshold:.4f}", help="Selected using validation data in Phase 7; kept fixed for the final test evaluation.")
    if st.button("Predict repeat-purchase probability", type="primary"):
        try:
            with st.spinner("Scoring customer snapshots..."):
                predictions = predict_repeat_purchase(features)
                output = pd.concat([features.reset_index(drop=True), predictions.drop(columns=["CustomerID"], errors="ignore").reset_index(drop=True)], axis=1)
            output["PredictionLabel"] = np.where(output["PredictedRepeatPurchase90D"].eq(1), "Higher predicted likelihood", "Lower predicted likelihood")
            st.success(f"Scored {len(output):,} customer rows.")
            positive = int(output["PredictedRepeatPurchase90D"].sum())
            k1, k2, k3 = st.columns(3)
            k1.metric("Scored customers", f"{len(output):,}")
            k2.metric("Above-threshold predictions", f"{positive:,}")
            k3.metric("Above-threshold share", f"{positive / len(output):.1%}" if len(output) else "—")
            st.bar_chart(output["PredictedProbability"].rename("Predicted probability").reset_index(drop=True))
            st.dataframe(output, use_container_width=True, hide_index=True)
            csv_download_button(output, "repeat_purchase_predictions.csv")
            st.caption("Probabilities estimate the historical target definition. They are not guaranteed outcomes or evidence of incremental campaign lift.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

elif page == "Business Insights":
    st.title("Business Insights & Recommendations")
    st.write("These recommendations are grounded in the Phase 6 segment profiles and Phase 9 evidence files.")
    st.dataframe(business_playbooks, use_container_width=True, hide_index=True)

    st.subheader("Country-level historical summary")
    country_view = country_summary.sort_values("NetSalesAfterRecordedCreditsProxy", ascending=False).head(12).set_index("Country")
    st.bar_chart(country_view[["NetSalesAfterRecordedCreditsProxy"]].rename(columns={"NetSalesAfterRecordedCreditsProxy": "Net-sales-after-credits proxy"}))
    st.dataframe(country_summary.sort_values("NetSalesAfterRecordedCreditsProxy", ascending=False), use_container_width=True, hide_index=True)

    st.subheader("Segment-level business facts")
    facts = load_csv("phase9_outputs/phase9_segment_business_facts.csv")
    st.dataframe(facts, use_container_width=True, hide_index=True)
    st.caption("Use these findings to design controlled tests. Validate margins, stock, return costs, contact permissions, and current customer data before acting.")

elif page == "Model Performance":
    st.title("Model Performance")
    st.write("Historical validation comparison and the independently recalculated final test metrics from Phase 8.")
    m = test_metrics.iloc[0]
    cols = st.columns(4)
    cols[0].metric("ROC-AUC", f"{m['ROC_AUC']:.3f}")
    cols[1].metric("Average precision", f"{m['AveragePrecision']:.3f}")
    cols[2].metric("F1-score", f"{m['F1']:.3f}")
    cols[3].metric("Brier score", f"{m['BrierScore']:.3f}")

    st.subheader("Candidate model comparison — validation set")
    val_chart = validation_comparison.set_index("Model")[["ROC_AUC", "AveragePrecision"]]
    st.bar_chart(val_chart)
    st.dataframe(validation_comparison.sort_values("ROC_AUC", ascending=False), use_container_width=True, hide_index=True)

    st.subheader("Final test metrics — selected Gradient Boosting model")
    st.dataframe(test_metrics, use_container_width=True, hide_index=True)
    confusion = load_csv("phase8_outputs/phase8_test_confusion_matrix.csv")
    st.subheader("Final test confusion matrix")
    st.dataframe(confusion, use_container_width=True, hide_index=True)
    st.caption("The test snapshot is historical (2011-09-10); the 90-day outcome window ends 2011-12-09. Metrics should not be assumed to represent current performance.")

elif page == "About & Limitations":
    st.title("About This Project")
    st.markdown(
        """
        **Project:** E-commerce Customer Segmentation and Repeat-Purchase Prediction  
        **Methods:** RFM and customer feature engineering, K-Means clustering, and a Gradient Boosting classifier.  
        **Data period:** 1 December 2010 to 9 December 2011.  
        **Repeat-purchase target:** at least one qualifying positive-value invoice in the 90 days after a customer snapshot.
        """
    )
    st.subheader("Important limitations")
    st.markdown(
        """
        - The dataset and model evaluation are historical; the source data ends on 9 December 2011.
        - The app scores engineered customer-level feature tables, not raw transaction rows.
        - Feature definitions and point-in-time rules must match the original training workflow.
        - Segment labels describe historical clusters; they are not future outcome predictions.
        - The net-sales-after-recorded-credits measure is a proxy, not audited revenue or profit.
        - No campaign lift, causal impact, or profitability is established by these models.
        - Before operational use, refresh data, validate features, check drift/calibration, review consent and suppression rules, and run controlled experiments.
        - Only load trusted `.joblib` model artifacts because serialized Python objects can execute code when loaded.
        """
    )
    st.subheader("Model card")
    st.markdown(project_file("deployment/MODEL_CARD.md").read_text(encoding="utf-8"))

st.sidebar.divider()
st.sidebar.caption("Local Streamlit application · Project Phases 1–10")
