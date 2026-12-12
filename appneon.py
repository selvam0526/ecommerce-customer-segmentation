"""E-commerce Customer Segmentation and Repeat-Purchase Prediction: Streamlit app (Neon cyberpunk theme).

Put the streamlit_themes folder inside your project root (next to src/ and data/).
Run from the project root:

    streamlit run streamlit_themes/neon-cyberpunk/appneon.py

Theme config: copy configneon.toml to .streamlit/config.toml, or run with the flags instead:

    streamlit run streamlit_themes/neon-cyberpunk/appneon.py --theme.base dark --theme.primaryColor "#00E5FF" --theme.backgroundColor "#07060F" --theme.secondaryBackgroundColor "#100E22" --theme.textColor "#E8ECFF"

Pages: 1) Dashboard   2) Customer lookup   3) Upload and score
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _candidate in [ROOT, *ROOT.parents]:
    if (_candidate / "data").is_dir() and (_candidate / "src").is_dir():
        ROOT = _candidate
        break
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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

DATA_DIR = ROOT / "data"
SAMPLE_FILE = DATA_DIR / "sample_transactions.csv"

# Design tokens -------------------------------------------------------------------------
TEXT, SOFT = "#E8ECFF", "#8A88B8"
CYAN, MAGENTA, YELLOW, VIOLET = "#00E5FF", "#FF2BD6", "#FFE600", "#8B5CFF"
GRID = "rgba(0,229,255,0.09)"
LINE = "rgba(0,229,255,0.28)"
SEGMENT_COLORS = {HIGHER_VALUE: CYAN, LOWER_ENGAGEMENT: MAGENTA, DEVELOPING: YELLOW}
PAGES = ["Dashboard", "Customer lookup", "Upload and score"]
PAGE_ICONS = {"Dashboard": "📊", "Customer lookup": "🔎", "Upload and score": "📤"}

st.set_page_config(page_title="Customer Segmentation & Repeat-Purchase Prediction", page_icon="🛒", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;600;700&family=Exo+2:wght@400;500;600;700&display=swap');

.stApp, button, input, textarea { font-family: 'Exo 2', system-ui, -apple-system, 'Segoe UI', sans-serif; }
h1, h2, h3, h4 { font-family: 'Chakra Petch', 'Exo 2', system-ui, sans-serif; color: #E8ECFF; letter-spacing: 0.01em; }
h3 { font-size: 1.1rem; font-weight: 600; }
[data-testid="stCaptionContainer"] { color: #8A88B8; }

/* Backdrop: faint grid plus two glows */
.stApp {
  background-color: #07060F;
  background-image:
    radial-gradient(circle at 8% 0%, rgba(255, 43, 214, 0.16) 0, rgba(255, 43, 214, 0) 36%),
    radial-gradient(circle at 96% 8%, rgba(0, 229, 255, 0.14) 0, rgba(0, 229, 255, 0) 34%),
    linear-gradient(rgba(0, 229, 255, 0.045) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0, 229, 255, 0.045) 1px, transparent 1px);
  background-size: auto, auto, 44px 44px, 44px 44px;
  background-attachment: fixed;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], header[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.8rem; padding-bottom: 4rem; max-width: 1260px; }

/* Panels: dark fill, thin neon edge, faint glow */
[data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"] {
  background: rgba(16, 14, 34, 0.86); border: 1px solid rgba(0, 229, 255, 0.26); border-radius: 8px;
  box-shadow: 0 0 22px rgba(0, 229, 255, 0.07), inset 0 0 0 1px rgba(255, 255, 255, 0.02); }
[data-testid="stMetric"] { padding: 16px 18px; border-top: 2px solid #00E5FF; }
[data-testid="stMetricLabel"] p { font-size: 0.78rem; font-weight: 600; color: #8A88B8; letter-spacing: 0.03em; }
[data-testid="stMetricValue"] { font-family: 'Chakra Petch', sans-serif; font-size: 1.75rem; font-weight: 600; color: #E8FBFF;
  text-shadow: 0 0 14px rgba(0, 229, 255, 0.55); }
[data-testid="stMetricDelta"] { font-size: 0.76rem; color: #8A88B8 !important; }
[data-testid="stMetricDelta"] svg { display: none; }
[data-testid="stDataFrame"] { border: 1px solid rgba(0, 229, 255, 0.26); border-radius: 8px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 8px; border: 1px solid rgba(0, 229, 255, 0.26); background: rgba(16, 14, 34, 0.86); }

/* Hero with HUD corner brackets */
.hero { position: relative; background: rgba(16, 14, 34, 0.86); border: 1px solid rgba(0, 229, 255, 0.22); border-radius: 4px;
  padding: 30px 34px; margin-bottom: 24px; box-shadow: 0 0 40px rgba(255, 43, 214, 0.08); }
.hero::before, .hero::after { content: ""; position: absolute; width: 26px; height: 26px; }
.hero::before { top: -2px; left: -2px; border-top: 3px solid #FF2BD6; border-left: 3px solid #FF2BD6; box-shadow: -4px -4px 14px rgba(255, 43, 214, 0.45); }
.hero::after { bottom: -2px; right: -2px; border-bottom: 3px solid #00E5FF; border-right: 3px solid #00E5FF; box-shadow: 4px 4px 14px rgba(0, 229, 255, 0.45); }
.hero h1 { font-size: 2rem; font-weight: 700; line-height: 1.18; margin: 0 0 10px 0; padding: 0; color: #FFFFFF; text-shadow: 0 0 18px rgba(0, 229, 255, 0.35); }
.hero p { color: #A9A7D3; font-size: 0.98rem; line-height: 1.6; max-width: 760px; margin: 0; }
.legend { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 18px; }
.chip { display: inline-flex; align-items: center; gap: 8px; padding: 5px 13px; border-radius: 4px; font-size: 0.8rem; font-weight: 600;
  background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.16); color: #E8ECFF; }
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

/* Sidebar */
[data-testid="stSidebar"] { background: #0A0818 !important; border-right: 1px solid rgba(0, 229, 255, 0.22); }
[data-testid="stSidebar"] hr { border-color: rgba(0, 229, 255, 0.18); }
.brand { display: flex; align-items: center; gap: 12px; margin: 6px 0 16px 0; }
.brand-mark { width: 42px; height: 42px; border-radius: 6px; display: flex; align-items: center; justify-content: center; font-size: 1.25rem;
  background: rgba(0, 229, 255, 0.08); border: 1px solid rgba(0, 229, 255, 0.5); box-shadow: 0 0 16px rgba(0, 229, 255, 0.3); }
.brand-name { font-family: 'Chakra Petch', sans-serif; font-weight: 700; font-size: 1.05rem; color: #FFFFFF; line-height: 1.15; }
.brand-sub { font-size: 0.74rem; color: #8A88B8; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 6px; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding: 11px 14px; border-radius: 4px; width: 100%; border-left: 3px solid transparent; cursor: pointer; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-weight: 600; font-size: 0.95rem; color: #A9A7D3; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(0, 229, 255, 0.06); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: rgba(0, 229, 255, 0.10); border-left-color: #00E5FF;
  box-shadow: inset 0 0 18px rgba(0, 229, 255, 0.10); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #00E5FF; }

/* Inputs */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"], [data-testid="stDateInput"] > div > div {
  background: rgba(255, 255, 255, 0.04) !important; border: 1px solid rgba(0, 229, 255, 0.30) !important; border-radius: 6px !important; }
[data-testid="stFileUploaderDropzone"] { background: rgba(0, 229, 255, 0.04); border: 1px dashed rgba(0, 229, 255, 0.45); border-radius: 8px; }

/* Tabs: neon underline */
[data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid rgba(0, 229, 255, 0.22); }
[data-baseweb="tab"] { height: 44px; padding: 0 18px; font-weight: 600; color: #8A88B8; letter-spacing: 0.02em; }
[data-baseweb="tab"][aria-selected="true"] { color: #00E5FF; text-shadow: 0 0 12px rgba(0, 229, 255, 0.6); }
[data-baseweb="tab-highlight"] { background-color: #00E5FF; height: 3px; box-shadow: 0 0 12px rgba(0, 229, 255, 0.8); }

/* Buttons */
.stDownloadButton button, .stButton button { background: transparent; color: #00E5FF; border: 1px solid #00E5FF; border-radius: 4px; padding: 0.55rem 1.2rem;
  font-weight: 700; letter-spacing: 0.03em; box-shadow: 0 0 14px rgba(0, 229, 255, 0.25); transition: background .15s ease, color .15s ease; }
.stDownloadButton button:hover, .stButton button:hover { background: #00E5FF; color: #07060F; border-color: #00E5FF; }
.stDownloadButton button:focus-visible, .stButton button:focus-visible { outline: 3px solid #FFE600; outline-offset: 3px; }

/* Customer card */
.badge { display: inline-block; padding: 5px 13px; border-radius: 4px; font-weight: 700; font-size: 0.8rem; letter-spacing: 0.02em; }
.cust-id { font-family: 'Chakra Petch', sans-serif; font-size: 2.1rem; font-weight: 700; color: #FFFFFF; margin: 12px 0 12px 0; text-shadow: 0 0 16px rgba(0, 229, 255, 0.4); }
.cust-row { display: flex; justify-content: space-between; padding: 10px 0; border-top: 1px dashed rgba(0, 229, 255, 0.28); font-size: 0.92rem; }
.cust-row span:first-child { color: #8A88B8; }
.cust-row span:last-child { color: #FFFFFF; font-weight: 700; }
.outlook { display: inline-block; margin-top: 4px; padding: 6px 14px; border-radius: 4px; border: 1px solid rgba(255, 43, 214, 0.6);
  background: rgba(255, 43, 214, 0.08); color: #FFD6F7; font-weight: 700; box-shadow: 0 0 14px rgba(255, 43, 214, 0.2); }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
@media (max-width: 720px) { .hero { padding: 22px 20px; } .hero h1 { font-size: 1.5rem; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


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


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def hero(title: str, subtitle: str, legend: bool = False) -> None:
    chips = ""
    if legend:
        chips = '<div class="legend">' + "".join(
            f'<span class="chip"><span class="dot" style="background:{c};box-shadow:0 0 8px {c}"></span>{name}</span>'
            for name, c in SEGMENT_COLORS.items()
        ) + "</div>"
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{chips}</div>', unsafe_allow_html=True)


def segment_badge(segment: str) -> str:
    color = SEGMENT_COLORS.get(segment, VIOLET)
    return (f'<span class="badge" style="color:{color};background:{color}1A;border:1px solid {color};'
            f'box-shadow:0 0 12px {color}55">{segment}</span>')


def style_fig(fig, height: int = 360):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=8, r=8, t=56, b=8),
        legend_title_text="",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Exo 2, system-ui, sans-serif", color=TEXT, size=13),
        title=dict(font=dict(size=15, family="Chakra Petch, Exo 2, sans-serif", color=TEXT), x=0.01, xanchor="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0, font=dict(color=SOFT)),
        hoverlabel=dict(bgcolor="#100E22", font_color=TEXT, bordercolor=CYAN),
        bargap=0.35,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=LINE, tickfont=dict(color=SOFT))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=LINE, tickfont=dict(color=SOFT))
    return fig


def draw(fig) -> None:
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def show_chart(fig, height: int = 360) -> None:
    """Draw a plotly figure inside a neon-edged panel."""
    style_fig(fig, height)
    with st.container(border=True):
        draw(fig)


# --------------------------------------------------------------------------------------
# Page 1: Dashboard
# --------------------------------------------------------------------------------------
def page_dashboard() -> None:
    hero(
        "Customer segmentation and repeat-purchase prediction",
        "Results of the notebook project on the UCI Online Retail data (1 Dec 2010 - 9 Dec 2011): "
        "customer segments from K-Means and a 90-day repeat-purchase model.",
        legend=True,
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

    st.write("")
    tab_seg, tab_sales, tab_prod, tab_model = st.tabs(
        ["Customer segments", "Sales trends", "Top products", "Repeat-purchase model"]
    )

    with tab_seg:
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
                color_discrete_sequence=[VIOLET, CYAN], title="Customers vs sales by segment (%)",
            )
            fig.update_traces(textposition="outside", cliponaxis=False, marker_cornerradius=3)
            fig.update_xaxes(title="")
            fig.update_yaxes(title="Percent")
            show_chart(fig, 400)
        with right:
            profile = seg.set_index("CustomerSegment")[
                ["CustomerCount", "MedianRecencyDays", "MedianFrequency", "MedianGrossMonetary",
                 "MedianAverageOrderValue", "MedianProductDiversity", "MedianCustomerTenureDays"]
            ].T
            profile.index = ["Customers", "Median recency (days)", "Median orders", "Median spend",
                             "Median order value", "Median distinct products", "Median tenure (days)"]
            st.markdown("### Segment profile (medians)")
            st.dataframe(profile.round(1))

        rec = load_table("segment_business_recommendations.csv")
        with st.expander("Business recommendations by segment", expanded=True):
            cols = st.columns(len(rec))
            for col, (_, row) in zip(cols, rec.iterrows()):
                with col:
                    st.markdown(segment_badge(row["CustomerSegment"]), unsafe_allow_html=True)
                    st.markdown(f"**Marketing**  \n{row['MarketingRecommendation']}")
                    st.markdown(f"**Inventory**  \n{row['InventoryRecommendation']}")

    with tab_sales:
        left, right = st.columns(2)
        with left:
            monthly = load_table("monthly_revenue.csv")
            fig = px.line(monthly, x="Month", y="Revenue", markers=True, title="Monthly revenue (known customers)")
            fig.update_traces(line=dict(color=CYAN, width=3), marker=dict(size=8, color=MAGENTA),
                              fill="tozeroy", fillcolor="rgba(0,229,255,0.12)")
            fig.update_xaxes(title="")
            show_chart(fig, 400)
            st.caption("December 2011 is a partial month (data ends 9 Dec 2011).")
        with right:
            country = load_table("country_revenue.csv").head(10).sort_values("Revenue")
            fig = px.bar(country, x="Revenue", y="Country", orientation="h", title="Top 10 countries by revenue")
            fig.update_traces(marker_color=MAGENTA, marker_cornerradius=3)
            fig.update_yaxes(title="")
            show_chart(fig, 400)

    with tab_prod:
        products = load_table("segment_product_demand.csv")
        chosen = st.selectbox("Segment", sorted(products["CustomerSegment"].unique()), key="product_segment")
        view = products.loc[products["CustomerSegment"] == chosen].sort_values("SalesRevenue", ascending=False).head(10)
        st.dataframe(view[["StockCode", "Description", "UnitsSold", "SalesRevenue", "CustomerCount", "InvoiceCount"]], hide_index=True)
        st.caption(
            "Lines bought by only one or two customers can reflect unusual bulk orders. "
            "Use these rankings as a demand signal, not as a stocking instruction."
        )

    with tab_model:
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
            st.markdown("### Test performance")
            st.dataframe(table, hide_index=True)
        with right:
            importance = load_table("feature_importance.csv").sort_values("AbsoluteImportance")
            fig = px.bar(importance, x="AbsoluteImportance", y="Feature", orientation="h", title="Feature importance")
            fig.update_traces(marker_color=YELLOW, marker_cornerradius=3)
            fig.update_xaxes(title="Importance")
            fig.update_yaxes(title="")
            show_chart(fig, 400)
        st.info(
            "Performance is moderate (ROC-AUC about 0.74) and the model is trained on a single retailer's "
            "one-year history, so treat the probabilities as a ranking aid and validate them before any "
            f"production use. Model: {meta.get('repeat_purchase_model', 'n/a')}, scikit-learn {meta.get('scikit_learn_version', 'n/a')}."
        )


# --------------------------------------------------------------------------------------
# Page 2: Customer lookup
# --------------------------------------------------------------------------------------
def probability_gauge(probability: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number=dict(suffix="%", font=dict(size=44, color="#FFFFFF", family="Chakra Petch, sans-serif"), valueformat=".1f"),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=0, tickfont=dict(color=SOFT, size=11)),
                bar=dict(color=CYAN, thickness=0.26),
                bgcolor="rgba(255,255,255,0.03)",
                borderwidth=0,
                steps=[
                    dict(range=[0, 33], color="rgba(255,43,214,0.26)"),
                    dict(range=[33, 66], color="rgba(255,230,0,0.20)"),
                    dict(range=[66, 100], color="rgba(0,229,255,0.20)"),
                ],
            ),
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=30, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Exo 2, sans-serif", color=TEXT))
    return fig


def page_lookup() -> None:
    scores = load_table("customer_scores.csv")
    as_of = scores["AsOfDate"].iloc[0]
    hero(
        "Customer lookup",
        f"Scores for every known customer in the project data, as of {as_of}. "
        "The outlook covers the 90 days after that date.",
    )

    ids = scores["CustomerID"].astype(int).tolist()
    customer_id = st.selectbox("CustomerID (type to search)", ids, index=0)
    row = scores.loc[scores["CustomerID"] == customer_id].iloc[0]
    medians = scores.loc[scores["CustomerSegment"] == row["CustomerSegment"]].median(numeric_only=True)

    left, right = st.columns([1, 1])
    with left:
        with st.container(border=True):
            st.markdown(
                f"""
                {segment_badge(row['CustomerSegment'])}
                <div class="cust-id">Customer {customer_id}</div>
                <div class="cust-row"><span>Segment</span><span>{row['CustomerSegment']}</span></div>
                <div class="cust-row"><span>Country</span><span>{row['Country']}</span></div>
                """,
                unsafe_allow_html=True,
            )
    with right:
        with st.container(border=True):
            probability = row["RepeatProbability90D"]
            if pd.isna(probability):
                st.warning("This customer has no positive-value invoice, so no repeat-purchase score is available.")
            else:
                st.markdown("**Chance of buying again within 90 days**")
                draw(probability_gauge(float(np.clip(probability, 0, 1))))
                st.markdown(f'<span class="outlook">{row["RepeatOutlook"]}</span>', unsafe_allow_html=True)

    st.markdown("### Customer profile versus their segment median")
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

    st.write("")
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
    hero(
        "Upload and score",
        "Score your own transactions. The app cleans the data, builds the same features as the notebook, "
        "assigns each customer to a segment and estimates the chance of a repeat purchase in the next 90 days.",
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

    st.markdown("### Data check")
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

    st.markdown("### Results")
    probability = scored["RepeatProbability90D"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers scored", fmt_int(len(scored)))
    k2.metric("Higher-value customers", fmt_int((scored["CustomerSegment"] == HIGHER_VALUE).sum()))
    k3.metric("Likely to buy again", fmt_int((scored["RepeatOutlook"] == "Likely to buy again").sum()))
    k4.metric("Average repeat probability", "n/a" if probability.notna().sum() == 0 else f"{probability.mean():.1%}")

    st.write("")
    left, right = st.columns(2)
    with left:
        counts = scored["CustomerSegment"].value_counts().rename_axis("Segment").reset_index(name="Customers")
        fig = px.pie(counts, names="Segment", values="Customers", hole=0.6, color="Segment",
                     color_discrete_map=SEGMENT_COLORS, title="Customers by segment")
        fig.update_traces(textinfo="percent", textfont=dict(color="#07060F"), marker=dict(line=dict(color="#07060F", width=3)))
        show_chart(fig)
    with right:
        scored_only = scored.dropna(subset=["RepeatProbability90D"])
        if scored_only.empty:
            st.info("No customer has a positive-value invoice, so no probabilities are available.")
        else:
            fig = px.histogram(scored_only, x="RepeatProbability90D", color="CustomerSegment", nbins=25,
                               color_discrete_map=SEGMENT_COLORS, title="Distribution of repeat probability")
            fig.update_xaxes(title="Probability of repeat purchase in 90 days")
            fig.update_yaxes(title="Customers")
            show_chart(fig)

    st.markdown("### Scored customers")
    st.dataframe(scored.sort_values("RepeatProbability90D", ascending=False), hide_index=True)
    st.download_button("Download scored customers (CSV)", csv_bytes(scored), "scored_customers.csv", "text/csv")


# --------------------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------------------
def main() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
              <div class="brand-mark">🛒</div>
              <div><div class="brand-name">Customer Insights</div>
              <div class="brand-sub">Segmentation &amp; repeat purchase</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio("Go to", PAGES, label_visibility="collapsed", format_func=lambda p: f"{PAGE_ICONS[p]}  {p}")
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
