from pathlib import Path
import logging
import math
import sys
from datetime import date, timedelta
from html import escape
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))

from components.backend_adapter import (
    execute_pricing_request,
    load_model_metadata,
)
from components.business_presets import (
    get_business_preset,
    get_preset_names,
)
from components.ui import (
    load_styles,
)

st.set_page_config(
    page_title="PriceSense | Hotel Revenue Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------
# Load Section 2.1 Design CSS
# ------------------------------------------------------------
base_css_path = ROOT / "assets" / "styles.css"
if base_css_path.is_file():
    load_styles(base_css_path)

CUSTOM_CSS = (
    "<style>\n"
    "/* Fixed Executive Light Canvas */\n"
    ".stApp {\n"
    "    background-color: #F4F7FA;\n"
    "    color: #0F172A;\n"
    "}\n"
    ".block-container { max-width: 1380px; padding: 1.5rem 2.25rem 1.75rem 2.25rem; }\n"
    "/* Hide extra subtitle/pills in Section 2.1 header */\n"
    ".ps-header-subtitle, .ps-header-badges, .ps-badge-row, .header-subtitle, .header-badges { display: none !important; }\n"
    "/* Distinct Deep-Navy Control Rail (Sidebar) */\n"
    "section[data-testid='stSidebar'] { background-color: var(--ps-blue); border-right: 1px solid #3D6084; }\n"
    "section[data-testid='stSidebar'] .block-container { padding: 1.35rem 1.15rem; }\n"
    "/* Sidebar Collapse Button (Inside Dark Navy Rail) */\n"
    "section[data-testid='stSidebar'] [data-testid='stSidebarHeader'] button,\n"
    "section[data-testid='stSidebar'] [data-testid='stSidebarCollapseButton'] button {\n"
    "    opacity: 1 !important;\n"
    "    visibility: visible !important;\n"
    "    color: #F1F5F9 !important;\n"
    "    background-color: rgba(255, 255, 255, 0.12) !important;\n"
    "    border: 1px solid rgba(241, 245, 249, 0.25) !important;\n"
    "    border-radius: 6px !important;\n"
    "}\n"
    "section[data-testid='stSidebar'] [data-testid='stSidebarHeader'] button:hover,\n"
    "section[data-testid='stSidebar'] [data-testid='stSidebarCollapseButton'] button:hover {\n"
    "    background-color: rgba(255, 255, 255, 0.24) !important;\n"
    "    border-color: #F1F5F9 !important;\n"
    "}\n"
    "section[data-testid='stSidebar'] [data-testid='stSidebarHeader'] button svg,\n"
    "section[data-testid='stSidebar'] [data-testid='stSidebarCollapseButton'] button svg {\n"
    "    color: #F1F5F9 !important;\n"
    "    fill: currentColor !important;\n"
    "}\n"
    "/* Re-Open Sidebar Button (Visible on Light Main Canvas When Collapsed) */\n"
    "[data-testid='stExpandSidebarButton'] button,\n"
    "[data-testid='collapsedControl'] button {\n"
    "    opacity: 1 !important;\n"
    "    visibility: visible !important;\n"
    "    color: #F1F5F9 !important;\n"
    "    background-color: var(--ps-blue) !important;\n"
    "    border: 1px solid #1E3A5F !important;\n"
    "    border-radius: 6px !important;\n"
    "}\n"
    "[data-testid='stExpandSidebarButton'] button svg,\n"
    "[data-testid='collapsedControl'] button svg {\n"
    "    color: #F1F5F9 !important;\n"
    "    fill: currentColor !important;\n"
    "}\n"
    "/* Crisp '?' Tooltip Icons in Sidebar (Stroke-Only so '?' Stays Visible) */\n"
    "section[data-testid='stSidebar'] [data-testid='stTooltipIcon'],\n"
    "section[data-testid='stSidebar'] [data-testid='stTooltipHoverTarget'] {\n"
    "    color: #F1F5F9 !important;\n"
    "}\n"
    "section[data-testid='stSidebar'] [data-testid='stTooltipIcon'] svg,\n"
    "section[data-testid='stSidebar'] [data-testid='stTooltipHoverTarget'] svg {\n"
    "    color: #F1F5F9 !important;\n"
    "    stroke: #F1F5F9 !important;\n"
    "    fill: none !important;\n"
    "}\n"
    "/* Keep Tooltip Popover Text Dark & Readable on White Background */\n"
    "div[data-baseweb='tooltip'], div[data-baseweb='tooltip'] * {\n"
    "    color: #0F172A !important;\n"
    "}\n"
    "/* Sidebar Typography & Cards */\n"
    "section[data-testid='stSidebar'] h1, section[data-testid='stSidebar'] h2, section[data-testid='stSidebar'] h3,\n"
    "section[data-testid='stSidebar'] p, section[data-testid='stSidebar'] label, section[data-testid='stSidebar'] .stMarkdown,\n"
    "section[data-testid='stSidebar'] [data-testid='stWidgetLabel'] p { color: #F1F5F9 !important; }\n"
    "section[data-testid='stSidebar'] [data-testid='stCaptionContainer'] p { color: #E2EDF9 !important; }\n"
    "section[data-testid='stSidebar'] .st-key-pricing_controls {\n"
    "    border: 1px solid #527598; background-color: var(--ps-blue); border-radius: 10px; padding: 0.85rem;\n"
    "}\n"
    "section[data-testid='stSidebar'] [data-testid='stExpander'] {\n"
    "    background-color: var(--ps-blue); border: 1px solid #527598; border-radius: 8px;\n"
    "}\n"
    "section[data-testid='stSidebar'] [data-testid='stExpander'] summary,\n"
    "section[data-testid='stSidebar'] [data-testid='stExpander'] summary p { color: #E2E8F0 !important; }\n"
    "/* Crisp White Inputs with Dark Text Inside the Navy Sidebar */\n"
    "section[data-testid='stSidebar'] input, section[data-testid='stSidebar'] [data-baseweb='select'] > div {\n"
    "    background-color: #FFFFFF !important; color: #0F172A !important;\n"
    "}\n"
    "/* Borderless, Transparent Focal Column for Recommended Room Price */\n"
    ".ps-hero-price-plain {\n"
    "    background: transparent !important;\n"
    "    border: none !important;\n"
    "    box-shadow: none !important;\n"
    "    padding: 0.5rem 0.25rem;\n"
    "    display: flex;\n"
    "    flex-direction: column;\n"
    "    justify-content: center;\n"
    "    height: 100%;\n"
    "}\n"
    ".ps-hero-label { font-size: 0.85rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #475569; margin-bottom: 0.25rem; }\n"
    ".ps-hero-price { font-size: 3.4rem; font-weight: 800; line-height: 1.05; color: #0F233C; letter-spacing: -0.03em; }\n"
    ".ps-hero-delta { font-size: 0.98rem; font-weight: 600; color: #0F233C; margin-top: 0.45rem; }\n"
    ".ps-hero-delta-muted { font-size: 0.95rem; font-weight: 500; color: #64748B; margin-top: 0.45rem; }\n"
    "/* Recommendation-Colored Action Card */\n"
    ".ps-action-card {\n"
    "    border-radius: 12px;\n"
    "    padding: 1.25rem 1.5rem;\n"
    "    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);\n"
    "    display: flex;\n"
    "    flex-direction: column;\n"
    "    justify-content: center;\n"
    "    height: 100%;\n"
    "    border: 1px solid;\n"
    "    border-left-width: 6px;\n"
    "}\n"
    ".ps-action-increase {\n"
    "    background: linear-gradient(135deg, #F0FDFA 0%, #CCFBF1 100%);\n"
    "    border-color: #99F6E4;\n"
    "    border-left-color: #0D9488;\n"
    "}\n"
    ".ps-action-increase .ps-hero-label, .ps-action-increase .ps-action-title { color: #115E59; }\n"
    ".ps-action-decrease {\n"
    "    background: linear-gradient(135deg, #F0F9FF 0%, #E0F2FE 100%);\n"
    "    border-color: #BAE6FD;\n"
    "    border-left-color: #0284C7;\n"
    "}\n"
    ".ps-action-decrease .ps-hero-label, .ps-action-decrease .ps-action-title { color: #075985; }\n"
    ".ps-action-neutral {\n"
    "    background: linear-gradient(135deg, #F8FAFC 0%, #F1F5F9 100%);\n"
    "    border-color: #CBD5E1;\n"
    "    border-left-color: #475569;\n"
    "}\n"
    ".ps-action-neutral .ps-hero-label, .ps-action-neutral .ps-action-title { color: #1E293B; }\n"
    ".ps-action-hold {\n"
    "    background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%);\n"
    "    border-color: #FDE68A;\n"
    "    border-left-color: #D97706;\n"
    "}\n"
    ".ps-action-hold .ps-hero-label, .ps-action-hold .ps-action-title { color: #92400E; }\n"
    ".ps-action-title { font-size: 1.28rem; font-weight: 700; margin-bottom: 0.35rem; }\n"
    ".ps-action-body { font-size: 0.95rem; color: #1E293B; line-height: 1.45; }\n"
    ".ps-action-meta { font-size: 0.82rem; color: #475569; margin-top: 0.65rem; padding-top: 0.55rem; border-top: 1px solid rgba(15, 23, 42, 0.1); }\n"
    "/* Supporting KPI Metric Cards */\n"
    "[data-testid='stMetric'] {\n"
    "    background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;\n"
    "    padding: 0.95rem 1.1rem; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);\n"
    "}\n"
    "[data-testid='stMetricLabel'] { font-size: 0.8rem; font-weight: 600; color: #475569; text-transform: uppercase; letter-spacing: 0.03em; }\n"
    "[data-testid='stMetricValue'] { font-size: 1.7rem; font-weight: 700; color: #0F233C; }\n"
    ".ps-card-header { font-size: 0.98rem; font-weight: 700; color: #0F233C; margin-bottom: 0.15rem; }\n"
    ".ps-card-sub { font-size: 0.82rem; color: #64748B; margin-bottom: 0.55rem; }\n"
    "button[kind='primary'] { background-color: var(--ps-blue) !important; border-color: #A9C2DA !important; color: #FFFFFF !important; font-weight: 600 !important; }\n"
    "button[kind='primary']:hover { background-color: #294C70 !important; border-color: #294C70 !important; }\n"
    "</style>"
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def number(value):
    return "N/A" if value is None else f"{value:,.2f}"


def percent(value):
    return "N/A" if value is None else f"{value:+.2f}%"


def get_action_theme_class(actionable: bool, price_change_pct) -> str:
    if not actionable:
        return "ps-action-hold"
    if price_change_pct is not None and price_change_pct > 1e-6:
        return "ps-action-increase"
    if price_change_pct is not None and price_change_pct < -1e-6:
        return "ps-action-decrease"
    return "ps-action-neutral"


STYLE = """
<style>
.block-container { max-width: 1120px; padding-top: 3.4rem; padding-bottom: 2rem; }
:root { --ps-blue: #0F233C; --ps-teal: #79E3D6; }
.ps-banner { background: var(--ps-blue);
  border-radius: 20px; padding: clamp(1.2rem, 4vw, 2.65rem); color: #f5fffc; margin-bottom: .7rem; }
.ps-banner h1 { width: 100%; color: #f5fffc; font-size: clamp(2.25rem, 5vw, 3.75rem);
  padding: 0; margin: 0 0 .35rem; letter-spacing: -.055em; line-height: 1.05; }
.ps-banner p { color: #FFFFFF; max-width: none; margin: 0; line-height: 1.55; font-weight: 400; }
.ps-banner .ps-context { color: var(--ps-teal); font-size: .9rem; font-weight: 700; margin-bottom: .65rem; }
.st-key-pricesense_navigation {
  width: 100%;
  border-bottom: 1px solid #c4d6d0;
  padding-bottom: .45rem;
  margin: .15rem 0 .55rem;
}
.st-key-pricesense_page button {
  min-width: 6rem;
  min-height: 2.75rem;
  font-weight: 600;
}
.st-key-pricesense_page button[aria-pressed="true"] {
  background-color: var(--ps-blue);
  border-color: var(--ps-blue);
  color: #fff;
}
.st-key-pricesense_page button:focus-visible {
  outline: 3px solid #569b86;
  outline-offset: 2px;
}
div.ps-action-card {
  width: 100%;
  box-sizing: border-box;
  background: var(--ps-blue);
  border-color: #527598;
}
div.ps-action-card :is(.ps-hero-label, .ps-action-title, .ps-action-body, .ps-action-meta) {
  color: #F1F5F9;
}
div.ps-action-card:not(.ps-action-hold) :is(.ps-hero-label, .ps-action-title) {
  color: var(--ps-teal);
}
.ps-hero-price-plain { margin-bottom: .85rem; }
.ps-hero-price-plain .ps-hero-label { margin-bottom: .45rem; }
.ps-hero-price-plain :is(.ps-hero-delta, .ps-hero-delta-muted) { margin-top: .65rem; }
div.ps-action-card { padding: 1.35rem 1.5rem; }
.ps-action-card .ps-hero-label { margin-bottom: .55rem; }
.ps-action-card .ps-action-title { margin-bottom: .7rem; }
.ps-action-card .ps-action-meta {
  border-top-color: #7794B1;
  margin-top: .95rem;
  padding-top: .8rem;
  line-height: 1.55;
}
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
:is(.st-key-pricing_kpi_revenue, .st-key-pricing_kpi_demand, .st-key-pricing_kpi_inventory) [data-testid="stMetric"] {
  background: transparent;
  border: 0;
  padding: 0;
  box-shadow: none;
}
[data-testid="stMarkdownContainer"] table { width: 100%; }
@media (max-width: 600px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  [data-testid="stMetricValue"] { font-size: 1.25rem; }
}
button[kind="primary"], button[kind="primaryFormSubmit"] {
  background: var(--ps-blue); border-color: #A9C2DA; color: white; }
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {
  background: #294C70; border-color: #A9C2DA; color: white; }
section[data-testid="stSidebar"] .ps-sidebar-heading { color: var(--ps-teal) !important; }
section[data-testid="stSidebar"] [data-testid="stSliderTickBar"] {
  opacity: 1 !important;
}
section[data-testid="stSidebar"] [data-testid="stSliderTickBar"] :is(p, span) {
  color: #F1F5F9 !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] details,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
section[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {
  background-color: var(--ps-blue) !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary :is(p, span, svg) {
  color: #F8FAFC !important;
}
section[data-testid="stSidebar"] .st-key-analyze_room_rate button {
  background: #B42334 !important;
  border-color: #E27A85 !important;
  color: #FFFFFF !important;
}
section[data-testid="stSidebar"] .st-key-analyze_room_rate button p { color: #FFFFFF !important; }
section[data-testid="stSidebar"] .st-key-analyze_room_rate button:hover {
  background: #941B2B !important;
}
button:focus-visible, summary:focus-visible { outline: 3px solid #569b86; outline-offset: 3px; }
</style>
"""

st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(
    '<div class="ps-banner"><div class="ps-context">Hotel Revenue Intelligence</div>'
    '<h1>PriceSense</h1>'
    '<p>See how a rate change could affect room sales, occupancy, and revenue.</p></div>',
    unsafe_allow_html=True,
)


def display_value(value, minimum=0.0):
    """Return a displayable backend value, including NumPy numbers."""
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) and numeric >= minimum else None


FEATURE_LABELS = {
    "rooms_on_books": "Rooms already booked",
    "historical_adr_30d": "Reference room rate",
    "historical_demand_7d": "7-day booking pace",
    "historical_demand_30d": "30-day booking pace",
    "historical_retention_rate": "Bookings expected to stay",
    "hotel_capacity": "Total rooms",
    "price_elasticity": "Guest response to price",
}

RESULT_LABELS = {
    "demand_scenario": "Demand scenario",
    "evaluated_price": "Nightly rate (source currency)",
    "candidate_price": "Nightly rate (source currency)",
    "simulated_incremental_revenue": "New-booking revenue (source currency)",
    "baseline_incremental_revenue": "New-booking revenue (source currency)",
    "benchmark_available": "Available",
    "expected_incremental_sales": "Expected new room sales",
    "price_strategy": "Pricing strategy",
}


def friendly_label(value):
    text = str(value)
    readable = text.replace("_", " ").strip()
    return FEATURE_LABELS.get(text, RESULT_LABELS.get(text, readable[:1].upper() + readable[1:]))


def friendly_warning(value):
    text = str(value)
    for feature, label in FEATURE_LABELS.items():
        text = text.replace(feature, label)
    return text


def compact_number(value, places=1, signed=False):
    rounded = round(value, places) or 0
    spec = f"{'+' if signed else ''},.{places}f"
    return format(rounded, spec).rstrip("0").rstrip(".")


def room_value(value):
    value = display_value(value)
    return f"{compact_number(value)} rooms" if value is not None else "Unavailable"


def validate_request(stay, inputs, policy):
    if not isinstance(stay, date) or stay < date.min + timedelta(days=30):
        return "Choose a stay date with a valid decision date 30 days earlier."
    limits = (
        (inputs, "rooms_on_books", 0, 5000),
        (inputs, "historical_adr_30d", .01, 10000),
        (inputs, "historical_demand_7d", 0, 5000),
        (inputs, "historical_demand_30d", 0, 5000),
        (inputs, "historical_retention_rate", 0, 1),
        (policy, "hotel_capacity", 1, 5000),
        (policy, "price_elasticity", -10, 0),
        (policy, "minimum_price_multiplier", .1, 1),
        (policy, "maximum_price_multiplier", 1, 5),
        (policy, "price_increment", .1, 100),
    )
    for values, key, low, high in limits:
        value = values.get(key)
        if value is None or not math.isfinite(value) or not low <= value <= high:
            bounds = f"{low:.0%} to {high:.0%}" if key.endswith(("rate", "multiplier")) else f"{low:g} to {high:g}"
            return f"Set {friendly_label(key).lower()} to a number from {bounds}."
    if inputs["rooms_on_books"] > policy["hotel_capacity"]:
        return "Rooms already booked exceed total rooms. Check the reservation count or the hotel's sellable capacity."
    span = inputs["historical_adr_30d"] * (policy["maximum_price_multiplier"] - policy["minimum_price_multiplier"])
    if math.ceil(span / policy["price_increment"]) + 2 > 10_000:
        return "This would test more than 10,000 rates. Increase the rate step or narrow the price limits."
    return None


def chart_points(candidates, kpis, elasticity):
    columns = ["candidate_price", "baseline_incremental_revenue"]
    if not isinstance(candidates, pd.DataFrame) or not set(columns).issubset(candidates):
        return pd.DataFrame(columns=columns)
    points = candidates[columns].apply(pd.to_numeric, errors="coerce").dropna()
    points = points[
        points["candidate_price"].map(math.isfinite)
        & points["baseline_incremental_revenue"].map(math.isfinite)
        & points["candidate_price"].gt(0)
    ].sort_values("candidate_price").drop_duplicates("candidate_price")
    if math.isclose(elasticity, -1.0, abs_tol=1e-9):
        demand = display_value(kpis.get("baseline_demand"))
        rate = display_value(kpis.get("reference_price"), .01)
        inventory = display_value(kpis.get("available_inventory"))
        if None not in (demand, rate, inventory):
            # Under unit elasticity, demand × rate is constant until limited by room supply.
            points = points.copy()
            points["baseline_incremental_revenue"] = (points["candidate_price"] * inventory).clip(upper=demand * rate)
    return points


def unit_elastic_tie(candidates, kpis, elasticity):
    if not math.isclose(elasticity, -1.0, abs_tol=1e-9):
        return False
    points = chart_points(candidates, kpis, elasticity)
    demand = display_value(kpis.get("baseline_demand"))
    rate = display_value(kpis.get("reference_price"), .01)
    inventory = display_value(kpis.get("available_inventory"))
    return (
        len(points) >= 2 and None not in (demand, rate, inventory)
        and demand > 0 and inventory >= demand * rate / points["candidate_price"].min()
    )


def friendly_table(frame):
    display = frame.rename(columns=friendly_label).copy()
    for col in display.select_dtypes(include="number"):
        digits = 1 if any(word in col.lower() for word in ("rooms", "occupancy", "demand", "sales")) else 2
        display[col] = display[col].map(lambda value: f"{value:,.{digits}f}" if pd.notna(value) else "Unavailable")
    for col in display.select_dtypes(include="bool"):
        display[col] = display[col].map({True: "Yes", False: "No"})
    return display


def render_strategies(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        st.info("This analysis did not return pricing benchmarks.")
        return
    cols = [col for col in ("strategy", "evaluated_price", "simulated_incremental_revenue", "benchmark_available") if col in frame]
    if not cols:
        st.info("This analysis did not return readable pricing benchmarks.")
        return
    frame = frame[cols].copy()
    if "benchmark_available" in frame:
        available = frame["benchmark_available"].map(lambda value: str(value).strip().casefold() in {"true", "yes", "1"})
        numeric_keys = [key for key in ("evaluated_price", "simulated_incremental_revenue") if key in frame]
        frame[numeric_keys] = frame[numeric_keys].where(available, axis=0)
        frame["benchmark_available"] = available
    if "strategy" in frame:
        frame["strategy"] = frame["strategy"].map(friendly_label)
    st.dataframe(friendly_table(frame), hide_index=True, width="stretch")


def render_training_ranges(result, inputs):
    ranges = result.get("training_ranges")
    if not isinstance(ranges, dict) or not ranges:
        try:
            metadata = load_model_metadata() or {}
            ranges = metadata.get("training_ranges") or metadata.get("feature_ranges")
        except (OSError, ValueError):
            ranges = None
    if not isinstance(ranges, dict):
        return
    rows = []
    for key, bounds in ranges.items():
        if key not in FEATURE_LABELS or key not in inputs:
            continue
        if isinstance(bounds, dict):
            low, high = bounds.get("min"), bounds.get("max")
        elif isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            low, high = bounds
        else:
            continue
        low, high = display_value(low), display_value(high)
        if low is None or high is None or low > high:
            continue
        value = inputs[key]
        if key == "historical_retention_rate":
            value_text, range_text = f"{value:.2%}", f"{low:.2%}–{high:.2%}"
        else:
            value_text, range_text = f"{value:,.2f}", f"{low:,.2f}–{high:,.2f}"
        rows.append({
            "Input": FEATURE_LABELS[key], "Entered": value_text, "Historical range": range_text,
            "Comparison": "Within range" if low <= value <= high else "Outside range",
        })
    if rows:
        st.subheader("Inputs compared with historical data")
        st.dataframe(rows, hide_index=True, width="stretch")


def render_before_after(kpis, actionable, analyzed_capacity):
    """Compare the two rates using existing simulation outputs."""
    reference_rate = display_value(kpis.get("reference_price"))
    reference_revenue = display_value(kpis.get("reference_incremental_revenue"))
    proposed_rate = display_value(kpis.get("recommended_price")) if actionable else reference_rate
    proposed_revenue = (
        display_value(kpis.get("simulated_incremental_revenue")) if actionable else reference_revenue
    )
    inventory = display_value(kpis.get("available_inventory"))
    capacity = display_value(analyzed_capacity, minimum=1.0)

    def compare_case(rate, revenue):
        # The simulation's new-booking revenue is the nightly rate times new room sales.
        sales = revenue / rate if revenue is not None and rate else None
        occupancy = None
        if sales is not None and capacity and inventory is not None and inventory <= capacity:
            retained = capacity - inventory
            occupancy = min(100.0, (retained + sales) / capacity * 100)
        return rate, sales, occupancy, revenue

    before = compare_case(reference_rate, reference_revenue)
    after = compare_case(proposed_rate, proposed_revenue)
    comparison = [
        ("Nightly room rate", 2, "", ""),
        ("Expected new room sales", 1, " rooms", " rooms"),
        ("Total occupancy", 1, "%", " pp"),
        ("Simulated revenue from new bookings", 2, "", ""),
    ]
    st.subheader("Before and after")
    st.caption(
        "Expected new sales are calculated from simulated new-booking revenue divided by the room rate. "
        "Occupancy adds those sales to existing bookings expected to stay. "
        "Money uses the source currency, and pp means percentage points."
    )
    after_title = "Recommended rate" if actionable else "Keep reference rate"
    rows = [
        f"| Measure | Reference rate | {after_title} | Change |",
        "|---|---:|---:|---:|",
    ]
    for (label, precision, unit, delta_unit), initial, suggested in zip(comparison, before, after):
        def formatted(value):
            if value is None:
                return "Unavailable"
            result = compact_number(value, precision) if unit else f"{value:,.{precision}f}"
            return result + unit

        before_text, after_text = formatted(initial), formatted(suggested)
        change = "Unavailable"
        if initial is not None and suggested is not None:
            delta = round(suggested - initial, precision) or 0
            change = (compact_number(delta, precision, signed=True) if unit else f"{delta:+,.{precision}f}") + delta_unit
        rows.append(f"| {label} | {before_text} | {after_text} | {change} |")
    st.markdown("\n".join(rows))



with st.container(key="pricesense_navigation", width="stretch"):
    page = st.segmented_control(
        "PriceSense pages",
        ["Dashboard", "About"],
        default="Dashboard",
        selection_mode="single",
        required=True,
        label_visibility="collapsed",
        key="pricesense_page",
    )

# ------------------------------------------------------------
# Left Control Sidebar
# ------------------------------------------------------------
default_stay_date = date.today() + timedelta(days=30)

with st.sidebar:
    st.markdown('<h3 class="ps-sidebar-heading">Plan a Stay</h3>', unsafe_allow_html=True)

    preset_names = list(get_preset_names())
    preset_name = st.selectbox(
        "Starting point",
        preset_names,
        format_func=friendly_label,
        key="pricing_preset",
        help="Loads sample inputs and assumptions. Replace them with your own hotel records or planned assumptions.",
    )
    st.caption(
        "Examples contain sample values. Use hotel records for bookings and pace, and enter your own pricing assumptions."
    )

    preset = get_business_preset(preset_name)
    u = preset["user_inputs"]
    a = preset["business_assumptions"]

    with st.container(key="pricing_controls"):
        st.markdown('<p class="ps-sidebar-heading"><strong>Stay details</strong></p>', unsafe_allow_html=True)

        stay_date = st.date_input(
            "Stay date",
            value=default_stay_date,
            key=f"date_{preset_name}",
            help="Defaults to 30 days from today so the 30-day advance cutoff aligns with today.",
        )

        reservations = st.number_input(
            "Rooms already booked",
            min_value=0,
            max_value=5000,
            value=int(u["rooms_on_books"]),
            step=1,
            key=f"rooms_{preset_name}",
            help="Count rooms already booked in your reservation system on the decision date, such as 40 rooms.",
        )

        adr = st.number_input(
            "Reference room rate",
            min_value=0.01,
            max_value=10000.0,
            value=float(u["historical_adr_30d"]),
            step=1.0,
            format="%.2f",
            key=f"adr_{preset_name}",
            help="From your rate history. Enter the average nightly rate over the last 30 days in your source currency, such as 117.50.",
        )
        capacity = st.number_input(
            "Total rooms",
            min_value=1,
            max_value=5000,
            value=int(a["hotel_capacity"]),
            step=1,
            key=f"capacity_{preset_name}",
            help="Count physical rooms available to operate for this stay, including booked rooms. For example, 100.",
        )

        with st.expander("Booking pace and price limits", expanded=False):
            st.caption("Booking pace comes from hotel records. Retention, price response, and price limits are assumptions.")
            demand7 = st.number_input(
                "7-day booking pace (Rooms per day)",
                min_value=0,
                max_value=5000,
                value=round(float(u["historical_demand_7d"])),
                step=1,
                key=f"d7_{preset_name}",
                help="From your booking history at the decision date. Enter average new rooms booked per day over the last 7 days, rounded to a whole room, such as 13.",
            )
            demand30 = st.number_input(
                "30-day booking pace (Rooms per day)",
                min_value=0,
                max_value=5000,
                value=round(float(u["historical_demand_30d"])),
                step=1,
                key=f"d30_{preset_name}",
                help="From your booking history at the decision date. Enter average new rooms booked per day over the last 30 days, rounded to a whole room, such as 13.",
            )

            elasticity = st.number_input(
                "Guest response to price (elasticity)",
                min_value=-10.0,
                max_value=0.0,
                value=float(a["price_elasticity"]),
                step=0.1,
                format="%.2f",
                key=f"elasticity_{preset_name}",
                help="Enter an assumed response. For example, −1.5 means a small 1% rate increase implies about 1.5% fewer new rooms demanded.",
            )

            retention = st.slider(
                "Bookings expected to stay (%)",
                min_value=0.0,
                max_value=100.0,
                value=round(float(u["historical_retention_rate"]) * 100, 2),
                step=0.01,
                format="%.6g",
                key=f"retention_{preset_name}",
                help="Estimate from past cancellations and no-shows. Enter 92.5 to assume 92.5% of existing bookings stay.",
            )

            minimum = st.slider(
                "Lowest rate (% of reference)",
                min_value=10.0,
                max_value=100.0,
                value=float(a["minimum_price_multiplier"]) * 100,
                step=0.01,
                format="%.6g",
                key=f"min_{preset_name}",
                help="Set your policy floor. Enter 80 to allow rates down to 80% of the reference rate.",
            )

            maximum = st.slider(
                "Highest rate (% of reference)",
                min_value=100.0,
                max_value=500.0,
                value=float(a["maximum_price_multiplier"]) * 100,
                step=0.01,
                format="%.6g",
                key=f"max_{preset_name}",
                help="Set your policy ceiling. Enter 120 to allow rates up to 120% of the reference rate.",
            )

            increment = st.number_input(
                "Rate step (currency units)",
                min_value=0.10,
                max_value=100.0,
                value=float(a["price_increment"]),
                step=0.50,
                format="%.2f",
                key=f"increment_{preset_name}",
                help="Choose the gap between rates the app tests, in source currency units. For example, 2.50.",
            )

        submitted = st.button(
            "Analyze room rate",
            key="analyze_room_rate",
            type="primary",
            width="stretch",
        )

    st.caption(
        "Monetary figures are expressed in source currency units. "
        "Human approval is required before publishing rate changes."
    )


# ------------------------------------------------------------
# Execution State (Wait Until User Clicks Analyze & Optimize)
# ------------------------------------------------------------
if "simple_result" not in st.session_state:
    st.session_state.simple_result = None
    st.session_state.simple_error = None
    st.session_state.simple_scenario = None

user_inputs = {
    "stay_date": stay_date.isoformat() if isinstance(stay_date, date) else None,
    "rooms_on_books": reservations,
    "historical_demand_7d": demand7,
    "historical_demand_30d": demand30,
    "historical_adr_30d": adr,
    "historical_retention_rate": retention / 100.0 if retention is not None else None,
}

business_assumptions = {
    "hotel_capacity": capacity,
    "price_elasticity": elasticity,
    "minimum_price_multiplier": minimum / 100.0 if minimum is not None else None,
    "maximum_price_multiplier": maximum / 100.0 if maximum is not None else None,
    "price_increment": increment,
}

current_request = (preset_name, user_inputs, business_assumptions)
previous_request = st.session_state.get("submitted_request")
inputs_changed = previous_request is not None and previous_request != current_request
if inputs_changed or submitted:
    st.session_state.simple_result = None
    st.session_state.simple_error = None
    st.session_state.simple_scenario = None

if submitted:
    st.session_state.submitted_request = current_request
    error = validate_request(stay_date, user_inputs, business_assumptions)
    if error:
        st.session_state.simple_error = error
    else:
        try:
            with st.spinner("Optimizing pricing recommendation..."):
                st.session_state.simple_result = execute_pricing_request(
                    user_inputs.copy(),
                    business_assumptions.copy(),
                )
            st.session_state.simple_scenario = preset_name
        except (ValueError, TypeError) as error:
            st.session_state.simple_error = "Check the stay date and booking inputs. " + friendly_warning(str(error))
        except Exception:
            logging.exception("PriceSense analysis failed")
            st.session_state.simple_error = (
                "Analysis could not be completed. "
                "Please review your inputs and try again."
            )
elif inputs_changed and page == "Dashboard":
    st.info("Inputs changed. Select Analyze room rate to see results for these settings.")



if submitted and st.session_state.simple_result is not None:
    st.session_state.display_result_stay = stay_date
    st.session_state.display_result_capacity = business_assumptions["hotel_capacity"]

if st.session_state.simple_error:
    st.error(st.session_state.simple_error)

if submitted and page == "About" and st.session_state.simple_result is not None:
    st.success("Analysis complete. Open Dashboard to compare the results.")

if page == "Dashboard":
    result = st.session_state.simple_result

    if result is not None:
        k = result["kpis"]
        rec = result.get("recommendation") or {}
        actionable = bool(k["actionable_recommendation"])
        before_rate = display_value(k.get("reference_price"), .01)
        after_rate = display_value(k.get("recommended_price"), .01)
        price_action = "Keep the reference rate"
        if actionable and before_rate is not None and after_rate is not None:
            if round(after_rate, 2) > round(before_rate, 2):
                price_action = "Raise the room rate"
            elif round(after_rate, 2) < round(before_rate, 2):
                price_action = "Lower the room rate"
        decision_reason = escape(friendly_warning(rec.get("recommendation_explanation") or
            "Review the Demand & risk tab and verify the booking inputs or room availability before analyzing again."))
        result_stay = st.session_state.get("display_result_stay", stay_date)
        decision_date = (result_stay - timedelta(days=30)).strftime("%b %d, %Y")
        action_theme = get_action_theme_class(actionable, k.get("price_change_pct"))

        # ------------------------------------------------------------
        # Recommended price and full-width action card
        if actionable:
            price_html = (
                "<div class='ps-hero-price-plain'>"
                "<div class='ps-hero-label'>Recommended Room Price</div>"
                f"<div class='ps-hero-price'>{number(k['recommended_price'])}</div>"
                f"<div class='ps-hero-delta'>{percent(k['price_change_pct'])} vs. reference ({number(k['reference_price'])})</div>"
                "</div>"
            )
        else:
            price_html = (
                "<div class='ps-hero-price-plain'>"
                "<div class='ps-hero-label'>Recommended Room Price</div>"
                "<div class='ps-hero-price'>No Price Recommendation</div>"
                f"<div class='ps-hero-delta-muted'>Reference rate: {number(k['reference_price'])}</div>"
                "</div>"
            )
        st.markdown(price_html, unsafe_allow_html=True)

        if actionable:
            action_html = (
                f"<div class='ps-action-card {action_theme}'>"
                "<div class='ps-hero-label'>Recommended Pricing Action</div>"
                f"<div class='ps-action-title'>{price_action}</div>"
                "<div class='ps-action-body'>"
                f"Adjust room rate from <strong>{number(k['reference_price'])}</strong> to "
                f"<strong>{number(k['recommended_price'])}</strong> ({percent(k['price_change_pct'])}) "
                f"within policy guardrails ({number(rec.get('minimum_permitted_price'))}&ndash;{number(rec.get('maximum_permitted_price'))})."
                "</div>"
                "<div class='ps-action-meta'>"
                f"Scenario: <strong>{escape(friendly_label(st.session_state.simple_scenario))}</strong> &bull; "
                f"Stay Date: <strong>{result_stay.strftime('%b %d, %Y')}</strong> &bull; "
                f"30-day pricing decision: <strong>{decision_date}</strong>"
                "</div>"
                "</div>"
            )
        else:
            action_html = (
                f"<div class='ps-action-card {action_theme}'>"
                "<div class='ps-hero-label'>Decision Status</div>"
                "<div class='ps-action-title'>Pricing is blocked</div>"
                f"<div class='ps-action-body'>{decision_reason}</div>"
                "<div class='ps-action-meta'>"
                f"Scenario: <strong>{escape(friendly_label(st.session_state.simple_scenario))}</strong> &bull; "
                f"Stay Date: <strong>{result_stay.strftime('%b %d, %Y')}</strong> &bull; "
                f"30-day pricing decision: <strong>{decision_date}</strong>"
                "</div>"
                "</div>"
            )
        st.markdown(action_html, unsafe_allow_html=True)
        if result_stay - timedelta(days=30) > date.today():
            st.caption("The decision date is in the future. The booking inputs and resulting forecasts are hypothetical.")
        if not -2.0 <= elasticity <= -.5:
            st.warning("Guest response is outside the evaluated range of −2.0 to −0.5. Treat this as a sensitivity example and review the result before using it.")

        # ------------------------------------------------------------
        # Divider Line Before Supporting Operational Metrics
        # ------------------------------------------------------------
        st.divider()

        c1, c2, c3 = st.columns(3, gap="medium")

        revenue_pct = k.get("simulated_revenue_change_pct")
        revenue_change = k.get("simulated_revenue_change")
        with c1.container(border=True, key="pricing_kpi_revenue"):
            st.metric(
                "Simulated Revenue Uplift" if revenue_pct is not None and revenue_pct > 0 else "Simulated Revenue Change",
                percent(revenue_pct) if actionable else "Unavailable",
                help="Projected percentage and currency change in incremental room revenue relative to holding the reference ADR.",
            )
            if actionable and revenue_change is not None and math.isfinite(revenue_change):
                st.caption(f"{number(revenue_change)} incremental delta")

        with c2.container(border=True, key="pricing_kpi_demand"):
            st.metric(
                "Forecast Demand",
                room_value(k.get("baseline_demand")),
                help="Predicted remaining incremental room demand at the reference price, before limiting sales to available rooms.",
            )
            lower = display_value(k.get("lower_demand"))
            upper = display_value(k.get("upper_demand"))
            if lower is not None and upper is not None and lower <= upper:
                st.caption(f"80% target band: {compact_number(lower)}–{compact_number(upper)} rooms")

        with c3.container(border=True, key="pricing_kpi_inventory"):
            st.metric(
                "Available Inventory",
                room_value(k.get("available_inventory")),
                help="Net unsold rooms available after adjusting existing reservations by the expected retention rate.",
            )
            min_rate = display_value(rec.get("minimum_permitted_price"), .01)
            max_rate = display_value(rec.get("maximum_permitted_price"), .01)
            if min_rate is not None and max_rate is not None and min_rate <= max_rate:
                st.caption(f"Permitted range: {number(min_rate)}–{number(max_rate)}")

        st.caption("Money uses the source currency. Forecasts, room sales, and revenue are simulated estimates.")

        # ------------------------------------------------------------
        # Side-by-Side Visual Row
        # ------------------------------------------------------------
        tab_comparison, tab_bench, tab_scen, tab_limits = st.tabs(
            ["Rate comparison", "Compare pricing strategies", "Demand & risk", "Limitations"]
        )

        with tab_comparison:
            if actionable:
                render_before_after(k, actionable, st.session_state.get("display_result_capacity"))
            else:
                st.info("A before-and-after comparison requires a price recommendation. Review the decision status above.")
            if actionable:
                col_left, col_right = st.columns([1, 1.35], gap="medium")

                with col_left:
                    with st.container(border=True):
                        st.markdown(
                            "<div class='ps-card-header'>Revenue from new bookings</div>"
                            "<div class='ps-card-sub'>Simulated incremental revenue at reference vs. recommended rate</div>",
                            unsafe_allow_html=True,
                        )
                        ref_rev = k["reference_incremental_revenue"]
                        rec_rev = k["simulated_incremental_revenue"]
                        max_y = max(ref_rev, rec_rev)

                        fig_bar = go.Figure(
                            go.Bar(
                                x=["Reference Rate", "Recommended Rate"],
                                y=[ref_rev, rec_rev],
                                marker_color=["#94A3B8", "#0D9488"],
                                text=[number(ref_rev), number(rec_rev)],
                                textposition="outside",
                                width=0.45,
                            )
                        )
                        fig_bar.update_layout(
                            height=290,
                            margin=dict(l=10, r=10, t=20, b=10),
                            yaxis_title="New-booking revenue (source currency)",
                            yaxis=dict(
                                rangemode="tozero",
                                range=[0, max_y * 1.2 if max_y > 0 else 10],
                                gridcolor="#F1F5F9",
                            ),
                            xaxis=dict(showgrid=False),
                            showlegend=False,
                            plot_bgcolor="#FFFFFF",
                            paper_bgcolor="#FFFFFF",
                        )
                        st.plotly_chart(fig_bar, width="stretch")

                with col_right:
                    with st.container(border=True):
                        st.markdown(
                            "<div class='ps-card-header'>Revenue at different nightly rates</div>"
                            "<div class='ps-card-sub'>Simulated incremental revenue across all policy-permitted prices</div>",
                            unsafe_allow_html=True,
                        )
                        candidates = chart_points(result.get("candidate_simulation"), k, elasticity)
                        if math.isclose(elasticity, -1.0, abs_tol=1e-9):
                            st.caption("At elasticity −1.0, this illustration uses fractional sales. Revenue levels off once room supply stops limiting sales. The comparison table uses the pricing engine’s results.")

                        fig_curve = go.Figure(
                            go.Scatter(
                                x=candidates["candidate_price"],
                                y=candidates["baseline_incremental_revenue"],
                                mode="lines",
                                name="Simulated new-booking revenue",
                                line=dict(color="#0F233C", width=3),
                            )
                        )
                        fig_curve.add_vline(
                            x=k["reference_price"],
                            line_dash="dot",
                            line_color="#64748B",
                            annotation_text=f"Ref ({number(k['reference_price'])})",
                            annotation_position="top left",
                        )
                        fig_curve.add_vline(
                            x=k["recommended_price"],
                            line_dash="dash",
                            line_color="#0D9488",
                            annotation_text=f"Rec ({number(k['recommended_price'])})",
                            annotation_position="top right",
                        )
                        fig_curve.update_layout(
                            height=290,
                            margin=dict(l=10, r=10, t=25, b=10),
                            xaxis_title="Candidate room price",
                            yaxis_title="New-booking revenue (source currency)",
                            yaxis=dict(gridcolor="#F1F5F9"),
                            xaxis=dict(gridcolor="#F1F5F9"),
                            plot_bgcolor="#FFFFFF",
                            paper_bgcolor="#FFFFFF",
                        )
                        st.plotly_chart(fig_curve, width="stretch")
            else:
                st.info("Revenue charts are available when the analysis returns a rate recommendation.")

        with tab_bench:
            if not actionable:
                st.info("Pricing strategies are hidden because this scenario has no price recommendation.")
            else:
                benchmarks = result.get("benchmark_comparison")
                if isinstance(benchmarks, pd.DataFrame) and "demand_scenario" in benchmarks:
                    benchmarks = benchmarks[benchmarks["demand_scenario"].astype(str).str.casefold().eq("baseline")]
                render_strategies(benchmarks)
                if unit_elastic_tie(result.get("candidate_simulation"), k, elasticity):
                    st.caption("At elasticity −1.0, when available rooms cover demand across the tested rates, "
                               "several rates can tie on simulated revenue.")
                st.caption("A simple pricing strategy can tie the recommended rate. Simulated gains do not establish a real-world revenue lift.")

        with tab_scen:
            # Risk Disclosures (if any)
            risk_messages = [
                f"**{friendly_label(w.get('title') or w.get('code') or 'Advisory')}:** {friendly_warning(w.get('message', ''))}"
                for w in (result.get("warnings") or []) if isinstance(w, dict)
                if w.get("severity") in ("warning", "error")
            ]
            if risk_messages:
                for msg in risk_messages:
                    st.warning(msg)

            render_training_ranges(result, user_inputs)
            s1, s2, s3 = st.columns(3)
            s1.metric("Lower demand estimate", room_value(k.get("lower_demand")))
            s2.metric("Central demand estimate", room_value(k.get("baseline_demand")))
            s3.metric("Higher demand estimate", room_value(k.get("upper_demand")))
            if "scenario_evaluations" in result and not result["scenario_evaluations"].empty:
                st.dataframe(
                    friendly_table(result["scenario_evaluations"]),
                    hide_index=True,
                    width="stretch",
                )

        with tab_limits:
            st.markdown(
                "- **Horizon & Scope:** 30-day advance booking cutoff calibrated on City Hotel historical demand.\n"
                "- **Assumptions:** Price elasticity is user-specified rather than causally estimated from price experiments.\n"
                "- **Execution Policy:** Academic decision-support prototype; no automatic PMS/CRS rate execution."
            )


    else:
        if not st.session_state.simple_error and not inputs_changed:
            st.info(
                "Choose a hotel scenario and enter the stay details in the sidebar, "
                "then select **Analyze room rate**."
            )


else:
    st.header("About PriceSense")
    st.markdown(
        "**PriceSense** is an AI-powered hotel revenue management decision-support prototype "
        "developed at **Carnegie Mellon University's Tepper School of Business**. It helps "
        "revenue managers evaluate room pricing decisions at the **30-day advance booking cutoff** "
        "by combining machine learning demand forecasting with constrained price-response optimization."
    )

    st.markdown("**How It Works**")
    st.markdown(
        "- **1. Demand Forecasting:** Predicts remaining incremental room demand and an 80% target "
        "prediction interval using historical booking pace (7-day and 30-day demand) and calendar signals.\n"
        "- **2. Inventory Accounting:** Adjusts on-the-books reservations by the expected retention rate "
        "to estimate net available room capacity.\n"
        "- **3. Guardrailed Optimization:** Evaluates candidate prices within user-defined minimum and "
        "maximum rate multipliers under an assumed price elasticity to maximize expected incremental revenue."
    )

    st.markdown("**Intended Use & Operational Boundaries**")
    st.markdown(
        "- **Decision Support Only:** Designed for human-in-the-loop review. PriceSense does not "
        "automatically push rate changes to a Property Management System (PMS) or Central Reservation System (CRS).\n"
        "- **Calibration Scope:** Trained and validated on historical City Hotel reservation data.\n"
        "- **Currency & Units:** All monetary outputs reflect the source dataset's currency units."
    )

    st.subheader("Forecast performance")
    try:
        metadata = load_model_metadata() or {}
    except (OSError, ValueError):
        logging.exception("Unable to read forecast model metadata")
        metadata = {}
    model_label = metadata.get("model_name", "Random Forest D")
    mae_val = display_value(metadata.get("heldout_mae", 8.15))
    result_kpis = (st.session_state.simple_result or {}).get("kpis", {})
    coverage = display_value(result_kpis.get("historical_empirical_coverage_pct", 78.49))

    g1, g2, g3 = st.columns(3)
    g1.metric("Forecasting Model", str(model_label))
    g2.metric("Held-Out MAE", f"{mae_val:.2f} rooms" if mae_val is not None else "Unavailable")
    g3.metric(
        "Historical Coverage",
        f"{coverage:.2f}%" if coverage is not None else "Unavailable",
    )


st.caption("PriceSense | Carnegie Mellon University | Tepper School of Business")
