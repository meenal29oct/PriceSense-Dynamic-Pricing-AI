from datetime import date, timedelta
from copy import deepcopy
from html import escape
import logging
import math
import time
from pathlib import Path
import sys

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
    "/* Custom HTML Navy Executive Header */\n"
    ".ps-custom-header {\n"
    "    background: linear-gradient(135deg, #0F233C 0%, #163357 100%);\n"
    "    border: 1px solid #1E3A5F;\n"
    "    border-radius: 12px;\n"
    "    padding: 1.35rem 1.75rem;\n"
    "    margin-bottom: 1.35rem;\n"
    "    box-shadow: 0 2px 8px rgba(15, 35, 60, 0.12);\n"
    "}\n"
    ".ps-custom-header .ps-custom-eyebrow {\n"
    "    font-size: 0.85rem;\n"
    "    font-weight: 700;\n"
    "    text-transform: uppercase;\n"
    "    letter-spacing: 0.08em;\n"
    "    color: #79E3D6 !important;\n"
    "    margin-bottom: 0.25rem;\n"
    "}\n"
    ".ps-custom-header h1.ps-custom-title,\n"
    ".ps-custom-header .ps-custom-title {\n"
    "    font-size: 2.35rem !important;\n"
    "    font-weight: 800 !important;\n"
    "    line-height: 1.1 !important;\n"
    "    color: #FFFFFF !important;\n"
    "    letter-spacing: -0.025em;\n"
    "    margin: 0 0 0.4rem 0 !important;\n"
    "    padding: 0 !important;\n"
    "}\n"
    ".ps-custom-header p.ps-custom-subtitle,\n"
    ".ps-custom-header .ps-custom-subtitle {\n"
    "    font-size: 1.02rem;\n"
    "    font-weight: 400;\n"
    "    color: #CBD5E1 !important;\n"
    "    line-height: 1.4;\n"
    "    margin: 0 !important;\n"
    "}\n"
    "/* Distinct Deep-Navy Control Rail (Sidebar) */\n"
    "section[data-testid='stSidebar'] { background-color: #0F233C; border-right: 1px solid #1E3A5F; }\n"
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
    "    background-color: #0F233C !important;\n"
    "    border: 1px solid #1E3A5F !important;\n"
    "    border-radius: 6px !important;\n"
    "}\n"
    "[data-testid='stExpandSidebarButton'] button svg,\n"
    "[data-testid='collapsedControl'] button svg {\n"
    "    color: #F1F5F9 !important;\n"
    "    fill: currentColor !important;\n"
    "}\n"
    "/* Crisp '?' Tooltip Icons in Sidebar */\n"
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
    "/* Sidebar Typography, Expander Visibility & Cards */\n"
    "section[data-testid='stSidebar'] h1, section[data-testid='stSidebar'] h2, section[data-testid='stSidebar'] h3,\n"
    "section[data-testid='stSidebar'] p, section[data-testid='stSidebar'] label, section[data-testid='stSidebar'] .stMarkdown,\n"
    "section[data-testid='stSidebar'] [data-testid='stWidgetLabel'] p { color: #F1F5F9 !important; }\n"
    "section[data-testid='stSidebar'] .ps-sidebar-heading,\n"
    "section[data-testid='stSidebar'] .ps-sidebar-heading strong {\n"
    "    color: #79E3D6 !important;\n"
    "}\n"
    "section[data-testid='stSidebar'] [data-testid='stCaptionContainer'] p { color: #CBD5E1 !important; }\n"
    "section[data-testid='stSidebar'] [data-testid='stForm'] {\n"
    "    border: 1px solid #23436B; background-color: #152D4B; border-radius: 10px; padding: 0.85rem;\n"
    "}\n"
    "section[data-testid='stSidebar'] [data-testid='stExpander'] {\n"
    "    background-color: #102540 !important; border: 1px solid #3B6998 !important; border-radius: 8px;\n"
    "}\n"
    "section[data-testid='stSidebar'] [data-testid='stExpander'] summary,\n"
    "section[data-testid='stSidebar'] [data-testid='stExpander'] summary p,\n"
    "section[data-testid='stSidebar'] [data-testid='stExpander'] summary span,\n"
    "section[data-testid='stSidebar'] [data-testid='stExpander'] summary svg {\n"
    "    color: #FFFFFF !important;\n"
    "    fill: #FFFFFF !important;\n"
    "    font-weight: 600 !important;\n"
    "}\n"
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
    ".ps-hero-price { font-size: 3.1rem; font-weight: 800; line-height: 1.08; color: #0F233C; letter-spacing: -0.03em; }\n"
    ".ps-hero-price-blocked { font-size: 2.15rem; font-weight: 800; line-height: 1.15; color: #92400E; letter-spacing: -0.02em; }\n"
    ".ps-hero-delta { font-size: 0.98rem; font-weight: 600; color: #0F233C; margin-top: 0.45rem; }\n"
    ".ps-hero-delta-muted { font-size: 0.95rem; font-weight: 500; color: #475569; margin-top: 0.45rem; }\n"
    ".ps-limit-badge {
        display: inline-block;
        width: fit-content;
        margin-top: 0.55rem;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .ps-limit-bound { background-color: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
    .ps-limit-free { background-color: #E0F2FE; color: #075985; border: 1px solid #BAE6FD; }"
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
    ".ps-action-body { font-size: 0.95rem; color: #1E293B; line-height: 1.48; }\n"
    "/* Supporting KPI Metric Cards */\n"
    "[data-testid='stMetric'] {\n"
    "    background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;\n"
    "    padding: 0.95rem 1.1rem; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);\n"
    "}\n"
    "[data-testid='stMetricLabel'] { font-size: 0.8rem; font-weight: 600; color: #475569; text-transform: uppercase; letter-spacing: 0.03em; }\n"
    "[data-testid='stMetricValue'] { font-size: 1.65rem; font-weight: 700; color: #0F233C; }\n"
    ".ps-card-header { font-size: 0.98rem; font-weight: 700; color: #0F233C; margin-bottom: 0.15rem; }\n"
    ".ps-card-sub { font-size: 0.82rem; color: #475569; margin-bottom: 0.55rem; }\n"
    "/* Clean Card Styling for Before & After Markdown Table */\n"
    "[data-testid='stMarkdownContainer'] table { width: 100%; background-color: #FFFFFF; border-radius: 8px; }\n"
    "/* Crimson Red Analyze & Optimize Button */\n"
    "section[data-testid='stSidebar'] button[kind='primary'],\n"
    "section[data-testid='stSidebar'] button[kind='primaryFormSubmit'],\n"
    "button[kind='primary'], button[kind='primaryFormSubmit'] {\n"
    "    background-color: #B42334 !important; border-color: #E27A85 !important; color: #FFFFFF !important; font-weight: 600 !important;\n"
    "}\n"
    "section[data-testid='stSidebar'] button[kind='primary'] p,\n"
    "section[data-testid='stSidebar'] button[kind='primaryFormSubmit'] p {\n"
    "    color: #FFFFFF !important;\n"
    "}\n"
    "section[data-testid='stSidebar'] button[kind='primary']:hover,\n"
    "section[data-testid='stSidebar'] button[kind='primaryFormSubmit']:hover,\n"
    "button[kind='primary']:hover, button[kind='primaryFormSubmit']:hover {\n"
    "    background-color: #941B2B !important; border-color: #E27A85 !important;\n"
    "}\n"
    "section[data-testid='stSidebar'] [data-testid='stSidebarHeader'] button, section[data-testid='stSidebar'] [data-testid='stSidebarCollapseButton'] button { background-color: #ffffff !important; }\n"
"section[data-testid='stSidebar'] [data-testid='stSidebarHeader'] button, section[data-testid='stSidebar'] [data-testid='stSidebarCollapseButton'] button:hover { background-color: #ffffff !important; }\n"
    ".stAppToolbar > div .stToolbarActions, .stAppToolbar > div #MainMenu{display:none;}\n"
    ".stMainBlockContainer {padding-top:0 !important;}\n"
    ".stMainBlockContainer > .stVerticalBlock { margin-top: -20px;}\n"
    "Header.stAppHeader{background: transparent !important;}\n"
    "section[data-testid='stSidebar'] [data-testid='stExpander'] summary { background-color: #102540 !important; }\n"
    "section[data-testid='stSidebar'] .ps-field-error { color: #FCA5A5 !important; font-size: 0.78rem; }\n"
    "section[data-testid='stSidebar'] button[kind='primary']:disabled { opacity: 0.45 !important; cursor: not-allowed; }\n"
    "</style>"
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------
# Formatting, Validation, & Domain Label Helpers
# ------------------------------------------------------------
def number(value):
    return "N/A" if value is None else f"{float(value):,.2f}"

def currency(value):
    return "N/A" if value is None else f"${float(value):,.2f}"

def percent(value):
    return "N/A" if value is None else f"{float(value):+.2f}%"


def whole_rooms_floor(value):
    """Formats room counts as whole numbers, always rounding down."""
    return "N/A" if value is None else f"{math.floor(float(value)):,d}"


def display_value(value, minimum=0.0):
    """Return a displayable finite backend value, including NumPy numbers."""
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) and numeric >= minimum else None


def compact_number(value, places=1, signed=False):
    rounded = round(float(value), places) or 0.0
    spec = f"{'+' if signed else ''},.{places}f"
    return format(rounded, spec).rstrip("0").rstrip(".")


def get_action_theme_class(actionable: bool, price_change_pct) -> str:
    if not actionable:
        return "ps-action-hold"
    if price_change_pct is not None and price_change_pct > 1e-6:
        return "ps-action-increase"
    if price_change_pct is not None and price_change_pct < -1e-6:
        return "ps-action-decrease"
    return "ps-action-neutral"


FEATURE_LABELS = {
    "rooms_on_books": "Rooms already booked",
    "historical_adr_30d": "Reference room rate",
    "historical_demand_7d": "Weekly average demand (7-day pace)",
    "historical_demand_30d": "Monthly average demand (30-day pace)",
    "historical_retention_rate": "Retention rate",
    "hotel_capacity": "Total rooms",
    "price_elasticity": "Price elasticity",
    "minimum_price_multiplier": "Minimum rate limit (% of reference rate)",
    "maximum_price_multiplier": "Maximum rate limit (% of reference rate)",
    "price_increment": "Custom rate increment",
}

RESULT_LABELS = {
    "demand_scenario": "Demand scenario",
    "strategy": "Pricing strategy",
    "evaluated_price": "Nightly rate (source currency)",
    "candidate_price": "Nightly rate (source currency)",
    "simulated_incremental_revenue": "New-booking revenue (source currency)",
    "baseline_incremental_revenue": "New-booking revenue (source currency)",
    "benchmark_available": "Available",
    "expected_incremental_sales": "Expected new room sales",
    "price_strategy": "Pricing strategy",
    "baseline": "Baseline demand forecast (point estimate)",
    "lower": "Low-demand scenario (10th percentile bound)",
    "upper": "High-demand scenario (90th percentile bound)",
    "static_reference_adr": "Hold reference nightly rate",
    "heuristic_occupancy_rule": "Rule-based occupancy pricing",
    "unconstrained_optimal": "Unconstrained revenue-maximizing rate",
    "constrained_optimal": "PriceSense guardrailed recommendation",
    "recommended_optimal": "PriceSense guardrailed recommendation",
}


def friendly_label(value):
    text = str(value).strip()
    key = text.lower()
    if text in FEATURE_LABELS:
        return FEATURE_LABELS[text]
    if text in RESULT_LABELS:
        return RESULT_LABELS[text]
    if key in RESULT_LABELS:
        return RESULT_LABELS[key]
    readable = text.replace("_", " ").strip()
    return readable[:1].upper() + readable[1:]


def friendly_warning(value):
    text = str(value)
    for feature, label in FEATURE_LABELS.items():
        text = text.replace(feature, label)
    text = text.replace("No Action", "No Price Recommendation")
    return text


def field_errors(stay, inputs, policy):
    errors = {}
    if not isinstance(stay, date) or stay < date.min + timedelta(days=30):
        errors["stay_date"] = "Select a valid stay date."
    limits = (
        (inputs, "rooms_on_books", 0, 5000, "Enter between 0 and 5,000 rooms."),
        (inputs, "historical_adr_30d", 0.01, 10000, "Enter a rate between $0.01 and $10,000."),
        (inputs, "historical_demand_7d", 0, 5000, "Enter 0–5,000 rooms per day."),
        (inputs, "historical_demand_30d", 0, 5000, "Enter 0–5,000 rooms/day."),
        (inputs, "historical_retention_rate", 0, 1, "Select a retention rate from 0% to 100%."),
        (policy, "hotel_capacity", 1, 5000, "Enter between 1 and 5,000 rooms."),
        (policy, "price_elasticity", -10, 0, "Enter an elasticity between −10 and 0."),
        (policy, "minimum_price_multiplier", 0.1, 1, "Select a rate from 10% to 100%."),
        (policy, "maximum_price_multiplier", 1, 5, "Select a rate from 100% to 500%."),
        (policy, "price_increment", 0.1, 100, "Enter a step between $0.10 and $100."),
    )
    for values, key, low, high, message in limits:
        value = values.get(key)
        if value is None or not math.isfinite(value) or not low <= value <= high:
            errors[key] = message
    demand_keys = ("historical_demand_7d", "historical_demand_30d")
    if not any(k in errors for k in demand_keys):
        if 7 * inputs[demand_keys[0]] > 30 * inputs[demand_keys[1]] + 18.5:
            for key in demand_keys:
                errors[key] = "7-day total demand cannot exceed 30-day total demand. Adjust either value."
    price_keys = ("historical_adr_30d", "minimum_price_multiplier", "maximum_price_multiplier", "price_increment")
    if not any(k in errors for k in price_keys):
        if policy[price_keys[1]] > policy[price_keys[2]]:
            errors[price_keys[1]] = errors[price_keys[2]] = "Minimum rate cannot exceed maximum rate."
        else:
            span = inputs[price_keys[0]] * (policy[price_keys[2]] - policy[price_keys[1]])
            if math.ceil(span / policy[price_keys[3]]) + 2 > 10_000:
                suggested = math.ceil(span / 9998 * 100) / 100
                errors[price_keys[3]] = f"Increase the price step to {currency(suggested)} or more, or narrow the rate range."
    return errors


def validate_request(stay, inputs, policy):
    return next(iter(field_errors(stay, inputs, policy).values()), None)


def canonical_analysis_value(value):
    """Normalize missing values, NumPy scalars/arrays and tabular outputs."""
    if isinstance(value, pd.DataFrame):
        return ("frame", tuple(map(str, value.columns)),
                tuple(canonical_analysis_value(row) for row in value.itertuples(index=False, name=None)))
    if isinstance(value, pd.Series):
        return canonical_analysis_value(value.tolist())
    if isinstance(value, dict):
        return tuple(sorted((str(k), canonical_analysis_value(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(canonical_analysis_value(v) for v in value)
    if hasattr(value, "tolist"):
        return canonical_analysis_value(value.tolist())
    if value is None or bool(pd.isna(value)):
        return None
    if isinstance(value, float):
        return round(value, 10)
    return value


def same_analysis_value(left, right):
    return canonical_analysis_value(left) == canonical_analysis_value(right)


def analysis_snapshot(request, result):
    """Compare complete inputs and business-relevant results at stable precision."""
    def stable_output(value):
        value = canonical_analysis_value(value)
        def normalize(item):
            if isinstance(item, tuple):
                return tuple(normalize(part) for part in item)
            if isinstance(item, float):
                return round(item, 6)
            return item
        return normalize(value)

    return (
        canonical_analysis_value(request),
        stable_output({
            key: result.get(key) for key in (
                "kpis", "recommendation", "warnings", "training_ranges",
                "benchmark_comparison", "candidate_simulation",
            )
        }),
    )


def chart_points(candidates, kpis, elasticity):
    columns = ["candidate_price", "baseline_incremental_revenue"]
    if not isinstance(candidates, pd.DataFrame) or not set(columns).issubset(candidates):
        return pd.DataFrame(columns=columns)
    points = candidates[columns].apply(pd.to_numeric, errors="coerce").dropna()
    points = (
        points[
            points["candidate_price"].map(math.isfinite)
            & points["baseline_incremental_revenue"].map(math.isfinite)
            & points["candidate_price"].gt(0)
        ]
        .sort_values("candidate_price")
        .drop_duplicates("candidate_price")
    )
    if math.isclose(elasticity, -1.0, abs_tol=1e-9):
        demand = display_value(kpis.get("baseline_demand"))
        rate = display_value(kpis.get("reference_price"), 0.01)
        inventory = display_value(kpis.get("available_inventory"))
        if None not in (demand, rate, inventory):
            # Under unit elasticity, demand * rate is constant until limited by room supply.
            points = points.copy()
            points["baseline_incremental_revenue"] = (
                points["candidate_price"] * inventory
            ).clip(upper=demand * rate)
    points = points.copy()
    points["baseline_incremental_revenue"] = points["baseline_incremental_revenue"].round(2)
    return points


def unit_elastic_tie(candidates, kpis, elasticity):
    if not math.isclose(elasticity, -1.0, abs_tol=1e-9):
        return False
    points = chart_points(candidates, kpis, elasticity)
    demand = display_value(kpis.get("baseline_demand"))
    rate = display_value(kpis.get("reference_price"), 0.01)
    inventory = display_value(kpis.get("available_inventory"))
    return (
        len(points) >= 2
        and None not in (demand, rate, inventory)
        and demand > 0
        and inventory >= demand * rate / points["candidate_price"].min()
    )


def default_elasticity_boundary_applies(k, rec, analyzed_elasticity):
    """Check whether default elasticity (-1.5) & nonbinding inventory boundary conditions hold."""
    if not math.isclose(analyzed_elasticity, -1.5, abs_tol=1e-6):
        return False
    rec_price = display_value(k.get("recommended_price"), 0.01)
    min_price = display_value(rec.get("minimum_permitted_price"), 0.01)
    max_price = display_value(rec.get("maximum_permitted_price"), 0.01)
    inventory = display_value(k.get("available_inventory"))
    demand = display_value(k.get("baseline_demand"))
    ref_price = display_value(k.get("reference_price"), 0.01)
    if None in (rec_price, min_price, max_price, inventory, demand, ref_price):
        return False
    at_boundary = math.isclose(rec_price, min_price, abs_tol=0.02) or math.isclose(
        rec_price, max_price, abs_tol=0.02
    )
    projected_sales_at_rec = demand * ((rec_price / ref_price) ** analyzed_elasticity)
    nonbinding_inventory = inventory > projected_sales_at_rec + 1e-6
    return at_boundary and nonbinding_inventory


def friendly_table(frame):
    display = frame.rename(columns=friendly_label).copy()
    for col in display.select_dtypes(include="number"):
        if any(
            word in col.lower()
            for word in ("rooms", "occupancy", "demand", "sales")
        ):
            display[col] = display[col].map(
                lambda value: whole_rooms_floor(value) if pd.notna(value) else "Unavailable"
            )
        else:
            display[col] = display[col].map(
                lambda value: f"${value:,.2f}" if pd.notna(value) else "Unavailable"
            )
    for col in display.select_dtypes(include="bool"):
        display[col] = display[col].map({True: "Yes", False: "No"})
    for col in display.select_dtypes(include=["object", "string"]):
        if "scenario" in col.lower():
            display[col] = display[col].map(
                lambda value: friendly_label(value) if pd.notna(value) else "Unavailable"
            )
    return display


def render_strategies(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        st.info("This analysis did not return pricing benchmarks.")
        return
    cols = [
        col
        for col in (
            "strategy",
            "evaluated_price",
            "simulated_incremental_revenue",
            "benchmark_available",
        )
        if col in frame
    ]
    if not cols:
        st.info("This analysis did not return readable pricing benchmarks.")
        return
    frame = frame[cols].copy()
    if "benchmark_available" in frame:
        available = frame["benchmark_available"].map(
            lambda value: str(value).strip().casefold() in {"true", "yes", "1"}
        )
        numeric_keys = [
            key
            for key in ("evaluated_price", "simulated_incremental_revenue")
            if key in frame
        ]
        frame[numeric_keys] = frame[numeric_keys].where(available, axis=0)
        frame["benchmark_available"] = available
    if "strategy" in frame:
        frame["strategy"] = frame["strategy"].map(friendly_label)
    st.dataframe(friendly_table(frame), hide_index=True, use_container_width=True)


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
            value_text, range_text = f"{value:.0%}", f"{low:.0%}–{high:.0%}"
        else:
            value_text, range_text = f"{value:,.2f}", f"{low:,.2f}–{high:,.2f}"
        rows.append(
            {
                "Input": FEATURE_LABELS[key],
                "Entered": value_text,
                "Historical range": range_text,
                "Comparison": "Within range" if low <= value <= high else "Outside range",
            }
        )
    if rows:
        st.markdown("**Inputs Compared with Historical Training Ranges**")
        st.dataframe(rows, hide_index=True, use_container_width=True)


def build_recommendation_narrative(k, rec, actionable, analyzed_elasticity):
    """Provide a concise, two-sentence manager rationale for raising, lowering, or holding rates."""
    ref_rate = display_value(k.get("reference_price"), 0.01)
    rec_rate = display_value(k.get("recommended_price"), 0.01)
    ref_rev = display_value(k.get("reference_incremental_revenue"))
    rec_rev = display_value(k.get("simulated_incremental_revenue"))
    demand = display_value(k.get("baseline_demand"))
    inventory = display_value(k.get("available_inventory"))

    if not actionable:
        raw_reason = friendly_warning(
            rec.get(
                "recommendation_explanation",
                "Optimization is blocked because net available inventory is zero or input constraints prevent a valid rate adjustment.",
            )
        )
        clean_reason = escape(raw_reason.rstrip(". "))
        return (
            f"<strong>No rate change available:</strong> {escape(clean_reason)}. "
            f"With <strong>{whole_rooms_floor(inventory)} unsold rooms</strong> remaining against "
            f"<strong>{whole_rooms_floor(demand)} projected bookings</strong>, no rate adjustment can be recommended."
        )

    ref_sales = (ref_rev / ref_rate) if (ref_rev is not None and ref_rate) else None
    rec_sales = (rec_rev / rec_rate) if (rec_rev is not None and rec_rate) else None
    if None in (ref_rate, rec_rate, ref_sales, rec_sales, demand, inventory):
        return "Recommendation details are unavailable. Review the simulation before approving a rate."

    if rec.get("pricing_boundary_status") == "Fixed permitted price":
        return (
            f"<strong>Fixed-price policy:</strong> Only the reference nightly rate of "
            f"<strong>${number(ref_rate)}</strong> is permitted, so no alternative rates can be evaluated. "
            f"Expected new room sales remain at <strong>{whole_rooms_floor(ref_sales)} rooms</strong> with no simulated revenue change."
        )

    if round(rec_rate, 2) > round(ref_rate, 2):
        return (
            f"<strong>Opportunity to increase room revenue:</strong> "
            f"Given projected demand of "
            f"<strong>{whole_rooms_floor(demand)} rooms</strong>, "
            f"<strong>{whole_rooms_floor(inventory)} unsold rooms</strong>, "
            f"and assumed price elasticity of "
            f"<strong>{analyzed_elasticity:.2f}</strong>, "
            f"the simulation favors a higher nightly rate. "
            f"Raising the nightly rate from "
            f"<strong>${number(ref_rate)}</strong> to "
            f"<strong>${number(rec_rate)}</strong> "
            f"({percent(k.get('price_change_pct'))}) "
            f"changes expected sales from "
            f"<strong>{whole_rooms_floor(ref_sales)}</strong> to "
            f"<strong>{whole_rooms_floor(rec_sales)} rooms</strong> "
            f"with a simulated revenue change of "
            f"<strong>{percent(k.get('simulated_revenue_change_pct'))}</strong>."
        )

    if round(rec_rate, 2) < round(ref_rate, 2):
        return (
            f"<strong>Opportunity to fill unsold rooms:</strong> You have "
            f"<strong>{whole_rooms_floor(inventory)} unsold rooms</strong> against "
            f"<strong>{whole_rooms_floor(demand)} projected bookings</strong> at your "
            f"<strong>${number(ref_rate)}</strong> reference rate. "
            f"Lowering the nightly rate to <strong>${number(rec_rate)}</strong> ({percent(k.get('price_change_pct'))}) "
            f"is projected to grow sales from <strong>{whole_rooms_floor(ref_sales)}</strong> to "
            f"<strong>{whole_rooms_floor(rec_sales)} rooms</strong> and lift simulated revenue by "
            f"<strong>{percent(k.get('simulated_revenue_change_pct'))}</strong>."
        )

    return (
        f"<strong>Hold current rates:</strong> "
        f"The simulation recommends keeping your nightly rate at "
        f"<strong>${number(ref_rate)}</strong> under the current "
        f"demand forecast, available inventory and pricing limits. "
        f"With assumed elasticity of "
        f"<strong>{analyzed_elasticity:.2f}</strong>, "
        f"holding the rate captures an estimated "
        f"<strong>{whole_rooms_floor(ref_sales)} new bookings</strong> "
        f"with no simulated revenue change relative to the reference rate."
    )


def render_before_after(kpis, actionable, analyzed_capacity):
    """Compare reference vs. recommended rates using existing simulation outputs."""
    reference_rate = display_value(kpis.get("reference_price"))
    reference_revenue = display_value(kpis.get("reference_incremental_revenue"))
    proposed_rate = (
        display_value(kpis.get("recommended_price")) if actionable else reference_rate
    )
    proposed_revenue = (
        display_value(kpis.get("simulated_incremental_revenue"))
        if actionable
        else reference_revenue
    )
    inventory = display_value(kpis.get("available_inventory"))
    capacity = display_value(analyzed_capacity, minimum=1.0)

    def compare_case(rate, revenue):
        sales = revenue / rate if revenue is not None and rate else None
        occupancy = None
        if (
            sales is not None
            and capacity
            and inventory is not None
            and inventory <= capacity
        ):
            retained = capacity - inventory
            occupancy = min(100.0, (retained + sales) / capacity * 100)
        return rate, sales, occupancy, revenue

    before = compare_case(reference_rate, reference_revenue)
    after = compare_case(proposed_rate, proposed_revenue)
    comparison = [
        ("Nightly room rate", "currency", 2, "", ""),
        ("Expected new room sales", "rooms", 0, " rooms", " rooms"),
        ("Expected total occupancy", "float", 1, "%", "%"),
        ("Simulated revenue from new bookings", "currency", 2, "", ""),
    ]

    with st.container(border=True):
        st.markdown(
            "<div class='ps-card-header'>Before and After Rate Comparison</div>"
            "<div class='ps-card-sub'>"
            "Compare how the recommended rate could affect room sales, occupancy and revenue."
            "</div>",
            unsafe_allow_html=True,
        )
        after_title = "Recommended rate" if actionable else "Keep reference rate"
        rows = [
            f"| Measure | Reference rate | {after_title} | Change |",
            "|---|---:|---:|---:|",
        ]
        for (label, fmt_type, precision, unit, delta_unit), initial, suggested in zip(
            comparison, before, after
        ):

            def formatted(value):
                if value is None:
                    return "Unavailable"
                if fmt_type == "currency":
                    return currency(value)
                if fmt_type == "rooms":
                    return f"{whole_rooms_floor(value)}{unit}"
                res = compact_number(value, precision)
                return res + unit

            before_text, after_text = formatted(initial), formatted(suggested)
            change = "Unavailable"
            if initial is not None and suggested is not None:
                if fmt_type == "currency":
                    delta = round(suggested - initial, 2) or 0.0
                    sign = "+" if delta > 0 else ("-" if delta < 0 else "")
                    change = f"{sign}${abs(delta):,.2f}"
                elif fmt_type == "rooms":
                    delta = math.floor(float(suggested)) - math.floor(float(initial))
                    change = f"{delta:+d}{delta_unit}"
                else:
                    delta = round(suggested - initial, precision) or 0
                    change = (
                        compact_number(delta, precision, signed=True)
                        if unit
                        else f"{delta:+,.{precision}f}"
                    ) + delta_unit
            rows.append(f"| {label} | {before_text} | {after_text} | {change} |")
        st.markdown("\n".join(rows))


# ------------------------------------------------------------
# Left Control Sidebar
# ------------------------------------------------------------
default_stay_date = date.today() + timedelta(days=30)

with st.sidebar:
    st.markdown(
        '<h3 class="ps-sidebar-heading">Get a Recommended Room Rate</h3>',
        unsafe_allow_html=True,
    )

    preset_names = get_preset_names()
    #preset_name = st.selectbox(
    #    "Example scenario",
    #    preset_names,
    #    help="Loads sample inputs and assumptions. Replace them with your own hotel records or planned assumptions.",
    #)
    preset_name = get_preset_names()[0]
    st.caption(
        "Enter your booking details and pricing preferences to find a room rate that maximizes expected revenue for your selected stay date."
    )

    preset = get_business_preset(preset_name)
    u = preset["user_inputs"]
    a = preset["business_assumptions"]

    with st.container(border=True):
        st.markdown(
            '<p class="ps-sidebar-heading"><strong>Booking & Pricing Details</strong></p>',
            unsafe_allow_html=True,
        )

        error_slots = {}
        stay_date = st.date_input(
            "Stay Date",
            value=default_stay_date,
            key=f"date_{preset_name}",
            help=(
                'Date you want to optimize room pricing for. Use booking data from 30 days earlier.'
            ),
        )
        error_slots["stay_date"] = st.empty()

        reservations = st.number_input(
            "Rooms Booked",
            value=int(u["rooms_on_books"]),
            step=1,
            key=f"rooms_{preset_name}",
            help='Rooms already reserved for the selected stay date, as of the pricing decision date.',
        )
        error_slots["rooms_on_books"] = st.empty()

        adr = st.number_input(
            "Reference Room Rate ($)",
            value=float(u["historical_adr_30d"]),
            step=1.0,
            format="%.2f",
            key=f"adr_{preset_name}",
            help='Median nightly room rate over the 30 days before the pricing decision.',
        )
        error_slots["historical_adr_30d"] = st.empty()
        capacity = st.number_input(
            "Hotel Capacity",
            value=int(a["hotel_capacity"]),
            step=1,
            key=f"capacity_{preset_name}",
            help='Total rooms available for sale, including booked rooms.',
        )
        error_slots["hotel_capacity"] = st.empty()
        retention = st.slider(
            "Expected Retention Rate (%)",
            min_value=0,
            max_value=100,
            value=int(round(float(u["historical_retention_rate"] * 100))),
            step=1,
            key=f"retention_{preset_name}",
            help='Percentage of existing reservations expected to result in actual stays.',
        )
        error_slots["historical_retention_rate"] = st.empty()
        elasticity = st.number_input(
            "Assumed Price Elasticity",
            value=float(a["price_elasticity"]),
            step=0.1,
            format="%.2f",
            key=f"elasticity_{preset_name}",
            help="How strongly guests react to price changes. Guide: −0.8 = Business/low sensitivity, −1.5 = Typical leisure, −2.0 = Highly price-sensitive.",
        )
        st.caption("Guide: −0.8 (low sensitivity) · −1.5 (typical) · −2.0 (high sensitivity)")
        error_slots["price_elasticity"] = st.empty()


        with st.expander("Historical Demand & Price Limits", expanded=False):
            st.caption(
                "Enter historical demand and set your permitted price range."
            )
            st.caption("Rooms per day")
            d1, d2 = st.columns(2)
            demand7 = d1.number_input(
                "7-Day Avg. Demand",
                value=int(round(float(u["historical_demand_7d"]))),
                step=1,
                key=f"d7_{preset_name}",
                help='Average occupied rooms per day over 7 days, ending 45 days before the pricing decision.',
            )
            error_slots["historical_demand_7d"] = d1.empty()
            demand30 = d2.number_input(
                "30-Day Avg. Demand",
                value=int(round(float(u["historical_demand_30d"]))),
                step=1,
                key=f"d30_{preset_name}",
                help='Average occupied rooms per day over 30 days, ending 45 days before the pricing decision.',
            )
            error_slots["historical_demand_30d"] = d2.empty()

            demand_group_error = st.empty()

            minimum = st.slider(
                "Minimum Rate (% of Reference)",
                min_value=10,
                max_value=100,
                value=int(round(float(a["minimum_price_multiplier"] * 100))),
                step=5,
                key=f"min_{preset_name}",
                help='Lowest permitted room rate. 80% allows a 20% discount.',
            )
            error_slots["minimum_price_multiplier"] = st.empty()

            maximum = st.slider(
                "Maximum Rate (% of Reference)",
                min_value=100,
                max_value=500,
                value=int(round(float(a["maximum_price_multiplier"] * 100))),
                step=5,
                key=f"max_{preset_name}",
                help='Highest permitted room rate. 120% allows a 20% increase.',
            )
            error_slots["maximum_price_multiplier"] = st.empty()

            price_group_error = st.empty()

            increment = st.number_input(
                "Price Comparison Step",
                value=float(a["price_increment"]),
                step=0.50,
                format="%.2f",
                key=f"increment_{preset_name}",
                help='Price difference between consecutive rates evaluated.',
            )
            error_slots["price_increment"] = st.empty()

        user_inputs = {
            "stay_date": stay_date.isoformat() if isinstance(stay_date, date) else None,
            "rooms_on_books": int(reservations),
            "historical_demand_7d": float(demand7),
            "historical_demand_30d": float(demand30),
            "historical_adr_30d": float(adr),
            "historical_retention_rate": float(retention) / 100.0,
        }

        business_assumptions = {
            "hotel_capacity": int(capacity),
            "price_elasticity": float(elasticity),
            "minimum_price_multiplier": float(minimum) / 100.0,
            "maximum_price_multiplier": float(maximum) / 100.0,
            "price_increment": float(increment),
        }

        errors = field_errors(stay_date, user_inputs, business_assumptions)
        shared_fields = set()
        for keys, slot, prefix in (
            (("historical_demand_7d", "historical_demand_30d"), demand_group_error, "7-day total"),
            (("minimum_price_multiplier", "maximum_price_multiplier"), price_group_error, "Minimum rate cannot"),
        ):
            message = errors.get(keys[0], "")
            if message.startswith(prefix) and errors.get(keys[1]) == message:
                slot.markdown(
                    f"<div class='ps-field-error'>{escape(message)}</div>",
                    unsafe_allow_html=True,
                )
                shared_fields.update(keys)
        for field, message in errors.items():
            if field not in shared_fields:
                error_slots[field].markdown(
                    f"<div class='ps-field-error'>{escape(message)}</div>",
                    unsafe_allow_html=True,
                )
        if errors:
            widget_prefixes = {"stay_date": "date", "rooms_on_books": "rooms", "historical_adr_30d": "adr", "hotel_capacity": "capacity", "historical_retention_rate": "retention", "price_elasticity": "elasticity", "historical_demand_7d": "d7", "historical_demand_30d": "d30", "minimum_price_multiplier": "min", "maximum_price_multiplier": "max", "price_increment": "increment"}
            # Streamlit sanitizes widget keys into CSS classes.
            import re
            selectors = []
            for field in errors:
                css_key = re.sub(r"[^a-zA-Z0-9_-]", "-", f"{widget_prefixes[field]}_{preset_name}")
                selectors.extend((f".st-key-{css_key} [data-baseweb='input']", f".st-key-{css_key} [data-testid='stSlider']"))
            st.markdown("<style>" + ",".join(selectors) + "{outline:2px solid #F87171;border-radius:6px;}</style>", unsafe_allow_html=True)

        submitted = st.button(
            "Analyze & Optimize",
            type="primary",
            disabled=bool(errors),
            use_container_width=True,
        )

    st.caption(
        "Rates are shown in source currency ($). "
        "Review and approve recommendations before publishing rate changes."
    )


# ------------------------------------------------------------
# Custom HTML Navy Header & Executive Canvas
# ------------------------------------------------------------
st.markdown(
    "<div class='ps-custom-header'>"
    "<div class='ps-custom-eyebrow'>Hotel Revenue Intelligence</div>"
    "<h1 class='ps-custom-title' style='color: #FFFFFF;'>PriceSense</h1>"
    "<p class='ps-custom-subtitle' style='color: #CBD5E1;'>ML-powered demand forecasting and room rate optimization.</p>"
    "</div>",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Execution State (Retain Results Until Next Submission)
# ------------------------------------------------------------
current_request = (preset_name, user_inputs, business_assumptions)
# Keep the last completed analysis and history across ordinary UI reruns.
for state_key, default in (
    ("simple_result", None), ("simple_error", None),
    ("simple_scenario", None), ("analysis_error_kind", None),
    ("submitted_request", None), ("run_history", []),
    ("history_snapshots", set()),
):
    if state_key not in st.session_state:
        st.session_state[state_key] = default

validation_error = validate_request(stay_date, user_inputs, business_assumptions)

if submitted:
    # Invalid or failed submissions must not leave old recommendations on screen.
    st.session_state.simple_result = None
    st.session_state.simple_error = None
    st.session_state.simple_scenario = None
    st.session_state.analysis_error_kind = None
    st.session_state.submitted_request = deepcopy(current_request)

    if validation_error:
        st.session_state.simple_error = validation_error
        st.session_state.analysis_error_kind = "validation"
    else:
        try:
            loader = st.empty()
            start_time = time.monotonic()

            loader.markdown(
                """
                <style>
                @keyframes ps-spin {
                    to { transform: rotate(360deg); }
                }
                .ps-loader {
                    width: 36px;
                    height: 36px;
                    border: 4px solid #E2E8F0;
                    border-top-color: #0D9488;
                    border-radius: 50%;
                    animation: ps-spin 0.8s linear infinite;
                    flex-shrink: 0;
                }
                </style>

                <div style="
                    display: flex;
                    align-items: center;
                    gap: 20px;
                    padding: 30px;
                    background: #FFFFFF;
                    border: 1px solid #E2E8F0;
                    border-radius: 12px;
                ">
                    <div class="ps-loader"></div>
                    <div>
                        <div style="
                            font-size: 18px;
                            font-weight: 600;
                            color: #0F233C;
                        ">
                            Analyzing your pricing options...
                        </div>
                        <div style="
                            font-size: 14px;
                            color: #64748B;
                            margin-top: 5px;
                        ">
                            Forecasting demand and comparing room rates.
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            try:
                st.session_state.simple_result = execute_pricing_request(
                    user_inputs.copy(),
                    business_assumptions.copy(),
                )
            finally:
                elapsed = time.monotonic() - start_time
                time.sleep(max(0.0, 0.8 - elapsed))
                loader.empty()
            st.session_state.simple_scenario = preset_name
            st.session_state.display_result_stay = stay_date
            st.session_state.display_result_capacity = business_assumptions[
                "hotel_capacity"
            ]
            st.session_state.display_result_elasticity = business_assumptions[
                "price_elasticity"
            ]
            st.session_state.display_result_booked = user_inputs["rooms_on_books"]
            res_kpis = st.session_state.simple_result.get("kpis", {})
            rec_price = (
                currency(res_kpis.get("recommended_price"))
                if res_kpis.get("actionable_recommendation")
                else "No Price Recommendation"
            )
            snapshot = analysis_snapshot(current_request, st.session_state.simple_result)
            if snapshot not in st.session_state.history_snapshots:
                st.session_state.run_history.append(
                    {
                        "Run #": len(st.session_state.run_history) + 1,
                        "Stay Date": stay_date.isoformat(),
                        "Rooms Booked": int(reservations),
                        "Total sellable rooms": int(capacity),
                        "Reference Rate": currency(adr),
                        "7d / 30d Pace": f"{int(demand7)} / {int(demand30)}",
                        "Elasticity": f"{float(elasticity):.2f}",
                        "Retention": f"{int(retention)}%",
                        "Price Band": f"{int(minimum)}%–{int(maximum)}%",
                        "Price Comparison Step": currency(increment),
                        "Recommended Price": rec_price,
                        "Forecast Demand": whole_rooms_floor(res_kpis.get("baseline_demand")),
                        "Simulated Revenue Change": percent(res_kpis.get("simulated_revenue_change_pct")) if res_kpis.get("actionable_recommendation") else "N/A",
                    }
                )
                st.session_state.history_snapshots.add(snapshot)
        except (ValueError, TypeError) as error:
            st.session_state.analysis_error_kind = "execution"
            st.session_state.simple_result = None
            st.session_state.simple_error = (
                "Check the stay date and booking inputs. "
                + friendly_warning(str(error))
            )
        except Exception:
            st.session_state.analysis_error_kind = "execution"
            st.session_state.simple_result = None
            logging.exception("PriceSense analysis failed")
            st.session_state.simple_error = (
                "Analysis could not be completed. "
                "Please review your inputs and try again."
            )


previous_request = st.session_state.submitted_request
inputs_changed = previous_request is not None and not same_analysis_value(previous_request, current_request)
result = st.session_state.simple_result

if validation_error:
    st.error("Please correct the highlighted fields.")
    if result is not None:
        st.caption("")
elif inputs_changed:
    st.warning(
        "Inputs changed. Click **Analyze & Optimize** to update results."
    )
    if result is not None:
        st.caption("")
elif st.session_state.simple_error:
    st.error("**Analysis not completed.** " + st.session_state.simple_error
             + " Previous results are hidden.")
    result = None

if result is not None:
    k = result["kpis"]
    rec = result["recommendation"]
    analyzed_stay = st.session_state.get("display_result_stay", stay_date)
    decision_date = analyzed_stay - timedelta(days=30)
    st.caption(
        f"**Pricing Decision Date:** {decision_date:%B %d, %Y}  |  "
        f"**Selected Stay Date:** {analyzed_stay:%B %d, %Y}  |  "
        "**Forecast Horizon:** 30-Days"
    )
    actionable = bool(k["actionable_recommendation"])
    analyzed_elasticity = st.session_state.get(
        "display_result_elasticity", float(elasticity)
    )
    action_theme = get_action_theme_class(actionable, k.get("price_change_pct"))
    narrative_html = build_recommendation_narrative(
        k, rec, actionable, analyzed_elasticity
    )

    before_rate = display_value(k.get("reference_price"), 0.01)
    after_rate = display_value(k.get("recommended_price"), 0.01)
    price_action_title = "Keep the reference rate"
    if actionable and before_rate is not None and after_rate is not None:
        if round(after_rate, 2) > round(before_rate, 2):
            price_action_title = "Raise the room rate"
        elif round(after_rate, 2) < round(before_rate, 2):
            price_action_title = "Lower the room rate"

    if actionable and rec.get("pricing_boundary_status") == "Fixed permitted price":
        price_action_title = "Maintain the fixed reference rate"

    # ------------------------------------------------------------
    # Top Focal Row: Recommended Price + Explainable Action Card
    # ------------------------------------------------------------
    hero_left, hero_right = st.columns([1, 1.55], gap="large")

    with hero_left:
        if actionable:
            rec_p = display_value(k.get("recommended_price"), 0.01)
            min_p = display_value(rec.get("minimum_permitted_price"), 0.01)
            max_p = display_value(rec.get("maximum_permitted_price"), 0.01)

            if rec.get("pricing_boundary_status") == "Fixed permitted price":
                limit_label, limit_cls = "Fixed Permitted Rate", "ps-limit-bound"
            elif rec_p is not None and min_p is not None and math.isclose(rec_p, min_p, abs_tol=0.02):
                limit_label, limit_cls = "At Price Floor (Lowest Allowed)", "ps-limit-bound"
            elif rec_p is not None and max_p is not None and math.isclose(rec_p, max_p, abs_tol=0.02):
                limit_label, limit_cls = "At Price Ceiling (Highest Allowed)", "ps-limit-bound"
            else:
                limit_label, limit_cls = "Within Allowed Range", "ps-limit-free"

            left_html = (
                "<div class='ps-hero-price-plain'>"
                "<div class='ps-hero-label'>Recommended Room Price</div>"
                f"<div class='ps-hero-price'>{currency(k['recommended_price'])}</div>"
                f"<div class='ps-hero-delta'>{percent(k['price_change_pct'])} vs. reference ({currency(k['reference_price'])})</div>"
                f"<div class='ps-limit-badge {limit_cls}'>{limit_label}</div>"
                "</div>"
            )
        else:
            left_html = (
                "<div class='ps-hero-price-plain'>"
                "<div class='ps-hero-label'>Recommendation Status</div>"
                "<div class='ps-hero-price-blocked'>No Price Recommendation</div>"
                f"<div class='ps-hero-delta-muted'>Reference rate: {currency(k['reference_price'])}</div>"
                "</div>"
            )
        st.markdown(left_html, unsafe_allow_html=True)

    with hero_right:
        if actionable:
            right_html = (
                f"<div class='ps-action-card {action_theme}'>"
                "<div class='ps-hero-label'>Recommended Pricing Action</div>"
                f"<div class='ps-action-title'>{escape(price_action_title)}</div>"
                f"<div class='ps-action-body'>{narrative_html}</div>"
                "</div>"
            )
        else:
            blocked_title = friendly_warning(
                str(rec.get("recommendation_status") or "Pricing Optimization Blocked")
            )
            right_html = (
                f"<div class='ps-action-card {action_theme}'>"
                "<div class='ps-hero-label'>Why Pricing Is Blocked</div>"
                f"<div class='ps-action-title'>{escape(blocked_title)}</div>"
                f"<div class='ps-action-body'>{narrative_html}</div>"
                "</div>"
            )
        st.markdown(right_html, unsafe_allow_html=True)

    # ------------------------------------------------------------
    # Divider Line Before Supporting Operational Metrics
    # ------------------------------------------------------------
    st.divider()

    c1, c2, c3 = st.columns(3, gap="medium")

    c1.metric(
        "Simulated new-booking revenue change",
        percent(k["simulated_revenue_change_pct"]) if actionable else "N/A",
        f"{currency(k['simulated_revenue_change'])} incremental revenue"
        if actionable and k.get("simulated_revenue_change") is not None
        else "No rate change",
        delta_color="normal" if actionable else "off",
        help="Projected percentage and monetary change in incremental room revenue relative to keeping the reference room rate.",
    )
    c2.metric(
        "Forecast Demand",
        f"{whole_rooms_floor(k['baseline_demand'])} rooms",
        f"Predicted range: {whole_rooms_floor(k['lower_demand'])}–{whole_rooms_floor(k['upper_demand'])} rooms",
        delta_color="off",
        help="Predicted remaining incremental room demand at the reference price, rounded down to whole rooms.",
    )

    analyzed_capacity = st.session_state.get("display_result_capacity", capacity)
    analyzed_booked = st.session_state.get("display_result_booked", reservations)
    physically_unsold = max(0, int(analyzed_capacity) - int(analyzed_booked))
    avail_rooms = math.floor(float(k["available_inventory"])) if k.get("available_inventory") is not None else 0
    expected_cancellations = max(0, avail_rooms - physically_unsold)
    
    c3.metric(
        "Available Inventory",
        f"{whole_rooms_floor(k['available_inventory'])} rooms",
        f"{physically_unsold:,d} currently unsold + {expected_cancellations:,d} expected cancellations",
        delta_color="off",
        help=(
            f"Net rooms available after accounting for expected cancellations. "
            f"Permitted Price Range: {currency(rec.get('minimum_permitted_price'))}–{currency(rec.get('maximum_permitted_price'))}."
    )

    # Manager-friendly warnings; preserve backend warning conditions.
    risk_messages = []
    blocking_messages = []
    warning_copy = {
        "CAPACITY_CONFLICT": ("Overbooking Alert", "Expected occupied rooms exceed hotel capacity. Review existing reservations before making new pricing decisions. No price recommendation is available."),
        "NO_AVAILABLE_INVENTORY": ("No Rooms Available", "Existing reservations are expected to fill all available rooms. No new price recommendation is available."),
        "BOOKING_EXPOSURE": ("Potential Overbooking", "Current reservations exceed hotel capacity. Room availability depends on how many reservations result in actual stays."),
        "ZERO_BASELINE_DEMAND": ("No Additional Demand Expected", "The forecast predicts no additional occupied rooms. No new price recommendation is available."),
        "SCENARIO_REVENUE_DOWNSIDE": ("Revenue Risk", "The evaluated rate may generate less revenue than the reference rate under some demand scenarios."),
        "SCENARIO_OPPORTUNITY_COST": ("Pricing Uncertainty", "A different room rate may generate more revenue if actual demand differs from the forecast."),
    }
    for w in result.get("warnings") or []:
        if not isinstance(w, dict) or w.get("severity") not in ("warning", "error"):
            continue
        code = w.get("code")
        if code == "HISTORICAL_SUPPORT":
            raw = friendly_warning(w.get("message", ""))
            features = raw.split(":", 1)[-1].split(". Additional", 1)[0].strip().rstrip(".")
            title = "Forecast Reliability"
            message = (
                f"The following inputs are outside the model's "
                f"historical data range: {features}. "
                + (
                    "Review the recommendation carefully."
                    if actionable
                    else "Review the inputs carefully before proceeding."
                )
            )
        else:
            title, message = warning_copy.get(code, (
                friendly_label(w.get("title") or code or "Advisory"),
                friendly_warning(w.get("message", "")),
            ))
        text = f"**{title}:** {message}"
        if w.get("severity") == "error" or code in {"CAPACITY_CONFLICT", "NO_AVAILABLE_INVENTORY", "ZERO_BASELINE_DEMAND"}:
            blocking_messages.append(text)
        else:
            risk_messages.append(text)

    if not -2.0 <= analyzed_elasticity <= -0.5:
        risk_messages.append(
            f"**Unusual Price Sensitivity:** Your setting ({analyzed_elasticity:.2f}) is outside the tested range of −2.0 to −0.5. Treat the revenue estimates with extra caution."
        )
    today = date.today()
    if analyzed_stay < today:
        risk_messages.append(
            "**Historical Scenario:** The selected stay date "
            "is in the past. Results are for retrospective "
            "analysis and demonstration only."
        )
    elif decision_date < today:
        risk_messages.append(
            "**Forecast Timing:** The selected stay date is "
            "less than 30 days away. Use booking information "
            "from the original decision date for a valid "
            "30-day forecast."
        )
    elif analyzed_stay > today + timedelta(days=365):
        risk_messages.append(
            "**Long-Term Scenario:** The selected stay date "
            "is more than one year away. Results are hypothetical "
            "and may not reflect future market conditions."
        )

    if blocking_messages:
        st.error("\n\n".join(blocking_messages))
    if risk_messages:
        st.warning("**Important Pricing Considerations**\n\n" + "\n\n".join(risk_messages))

    # ------------------------------------------------------------
    # Operational Before & After Table + Side-by-Side Visual Row
    # ------------------------------------------------------------
    if actionable:
        render_before_after(
            k, actionable, st.session_state.get("display_result_capacity")
        )

    # ------------------------------------------------------------
    # Compact Bottom Tabs for Analytical Deep Dives
    # ------------------------------------------------------------
    tab_bench, tab_scen = st.tabs(
        [
            "Compare Pricing Strategies",
            "Demand & Revenue Risk",
        ]
    )

    with tab_bench:
        if not actionable:
            st.info(
                "Strategy benchmarks are hidden because no actionable price recommendation could be generated for this blocked scenario."
            )
        else:
            benchmarks = result.get("benchmark_comparison")
            if (
                isinstance(benchmarks, pd.DataFrame)
                and "demand_scenario" in benchmarks.columns
            ):
                benchmarks = benchmarks[
                    benchmarks["demand_scenario"].astype(str).str.lower() == "baseline"
                ]
            render_strategies(benchmarks)

            if rec.get("pricing_boundary_status") == "Fixed permitted price":
                st.markdown(
                    "**Strategy insight:** Your pricing policy allows only "
                    "the reference rate, so no alternative rate can be recommended."
                )

            elif math.isclose(
                k["recommended_price"],
                k["reference_price"],
                abs_tol=1e-8,
                rel_tol=0.0,
            ):
                st.markdown(
                    "**Strategy insight:** Maintaining the reference rate "
                    "is preferred under your selected assumptions."
                )

            elif (
                isinstance(benchmarks, pd.DataFrame)
                and not benchmarks.empty
                and {
                    "strategy",
                    "simulated_incremental_revenue",
                    "benchmark_available",
                }.issubset(benchmarks.columns)
            ):
                fixed_strategies = benchmarks[
                    ~benchmarks["strategy"].astype(str).str.contains(
                        "PriceSense", case=False, na=False
                    )
                    & benchmarks["benchmark_available"].map(
                        lambda value: str(value).strip().lower()
                        in {"true", "yes", "1"}
                    )
                ]

                fixed_revenues = pd.to_numeric(
                    fixed_strategies["simulated_incremental_revenue"],
                    errors="coerce",
                ).dropna()

                if not fixed_revenues.empty:
                    best_fixed_revenue = fixed_revenues.max()
                    optimized_revenue = k["simulated_incremental_revenue"]

                    if math.isclose(
                        optimized_revenue,
                        best_fixed_revenue,
                        abs_tol=0.005,
                        rel_tol=0.0,
                    ):
                        st.markdown(
                            "**Strategy insight:** The recommended rate "
                            "matches the simulated revenue of the "
                            "best-performing fixed pricing strategy."
                        )

                    elif optimized_revenue > best_fixed_revenue:
                        st.markdown(
                            "**Strategy insight:** PriceSense generates "
                            "higher simulated revenue than the fixed "
                            "pricing strategies evaluated."
                        )

                    else:
                        st.markdown(
                            "**Strategy insight:** A fixed pricing strategy "
                            "generates higher simulated revenue. Review "
                            "the comparison before selecting a rate."
                        )

            st.caption(
                "Revenue projections are based on your selected pricing "
                "assumptions and do not guarantee actual financial results."
            )

    with tab_scen:
        cov_pct = display_value(k.get("historical_empirical_coverage_pct"))
        cov_display = f"{cov_pct:.2f}%" if cov_pct is not None else "78.49%"

        st.markdown(
            "**Understanding Demand Uncertainty**\n\n"
            "Actual room demand may be higher or lower than the forecast. "
            "The estimates below show three possible demand scenarios to help you understand this uncertainty.\n\n"
            f"The forecast range captured **{cov_display}** of actual demand outcomes during historical testing, "
            "compared with a target of 80%. Future demand may fall outside this range, and revenue may be lower than expected."
        )

        s1, s2, s3 = st.columns(3)
        s1.metric("Lower Demand Bound", f"{whole_rooms_floor(k['lower_demand'])} rooms")
        s2.metric("Baseline Forecast", f"{whole_rooms_floor(k['baseline_demand'])} rooms")
        s3.metric("Upper Demand Bound", f"{whole_rooms_floor(k['upper_demand'])} rooms")

        

        render_training_ranges(result, st.session_state.submitted_request[1])

        if st.session_state.run_history:
            st.markdown("**Session Input & Run History**")
            st.caption("Only unique analyses are recorded. History is limited to this session.")
            history_df = pd.DataFrame(st.session_state.run_history).iloc[::-1]
            st.dataframe(history_df, hide_index=True, use_container_width=True)

    # Pricing insights remain available only for actionable recommendations.
    if actionable:
        with st.expander("**Pricing & Revenue Insights**", expanded=False):
            col_left, col_right = st.columns([1, 1.35], gap="medium")

            with col_left:
                with st.container(border=True):
                    st.markdown(
                        "<div class='ps-card-header'>Incremental Revenue Comparison</div>"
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
                            text=[currency(ref_rev), currency(rec_rev)],
                            textposition="outside",
                            width=0.45,
                        )
                    )
                    fig_bar.update_layout(
                        height=290,
                        margin=dict(l=10, r=10, t=20, b=10),
                        yaxis_title="Incremental Revenue",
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
                    st.plotly_chart(fig_bar, use_container_width=True)

            with col_right:
                with st.container(border=True):
                    st.markdown(
                        "<div class='ps-card-header'>Revenue Optimization Curve</div>"
                        "<div class='ps-card-sub'>Compare expected revenue from new bookings across permitted room rates</div>",
                        unsafe_allow_html=True,
                    )
                    candidates = chart_points(
                        result.get("candidate_simulation"), k, analyzed_elasticity
                    )
                    if rec.get("pricing_boundary_status") == "Fixed permitted price" or len(candidates) == 1:
                        st.info("Your pricing limits allow only one room rate, so a comparison chart is not needed.")
                    elif candidates.empty:
                        st.info("A revenue comparison chart is unavailable for this analysis.")
                    else:
                        if math.isclose(analyzed_elasticity, -1.0, abs_tol=1e-9):
                            st.caption(
                                "Under this price sensitivity assumption, changing the room rate does not increase estimated revenue once enough rooms are available."
                            )

                        fig_curve = go.Figure(
                            go.Scatter(
                                x=candidates["candidate_price"],
                                y=candidates["baseline_incremental_revenue"],
                                mode="lines",
                                name="Simulated Revenue",
                                line=dict(color="#0F233C", width=3),
                            )
                        )
                        fig_curve.add_vline(
                            x=k["reference_price"],
                            line_dash="dot",
                            line_color="#64748B",
                            annotation_text=f"Ref ({currency(k['reference_price'])})",
                            annotation_position="top left",
                        )
                        fig_curve.add_vline(
                            x=k["recommended_price"],
                            line_dash="dash",
                            line_color="#0D9488",
                            annotation_text=f"Rec ({currency(k['recommended_price'])})",
                            annotation_position="top right",
                        )
                        fig_curve.update_layout(
                            height=290,
                            margin=dict(l=10, r=10, t=25, b=10),
                            xaxis_title="Nightly Room Rate",
                            yaxis_title="Simulated New-Booking Revenue",
                            yaxis=dict(gridcolor="#F1F5F9", tickformat=",.2f"),
                            xaxis=dict(gridcolor="#F1F5F9"),
                            plot_bgcolor="#FFFFFF",
                            paper_bgcolor="#FFFFFF",
                        )
                        st.plotly_chart(fig_curve, use_container_width=True)

else:
    if not validation_error and not st.session_state.simple_error and not inputs_changed:
        st.info(
            "Enter your current booking details in the sidebar, "
            "then click **Analyze & Optimize** to generate a pricing recommendation."
        )

# ------------------------------------------------------------
# Collapsed About Section at the Bottom of the Page
# ------------------------------------------------------------
# ------------------------------------------------------------
# About PriceSense & Model Reliability
# ------------------------------------------------------------

with st.expander(
    "**About PriceSense & Model Reliability**",
    expanded=(result is None)
):

    st.markdown(
        "**PriceSense** is a machine learning-powered revenue "
        "management prototype designed for city hotels. Developed "
        "as a student course project at **Carnegie Mellon University's "
        "Tepper School of Business**, it forecasts additional occupied "
        "rooms and recommends nightly rates to maximize simulated "
        "new-booking revenue within inventory and pricing constraints."
    )

    # Compact application scope
    st.caption(
        "Hotel Data  |  30-day Forecast Horizon  |  "
        "One rate per stay date"
    )

    # Model performance
    metadata = load_model_metadata() or {}

    mae_val = metadata.get(
        "held_out_mae", 8.153292350039845
    )

    coverage_val = metadata.get(
        "empirical_uncertainty_coverage_pct",
        78.49462365591397
    )

    g1, g2, g3 = st.columns(3)

    g1.metric(
        "Forecasting Model",
        "Random Forest"
    )

    g2.metric(
        "Average Forecast Error",
        f"{float(mae_val):.2f} rooms",
        help=(
            "Mean Absolute Error (MAE) measured "
            "on held-out historical test dates."
        )
    )

    g3.metric(
        "Historical Interval Coverage",
        f"{float(coverage_val):.2f}%",
        help=(
            "Percentage of held-out observations "
            "within the forecast interval. "
            "Target coverage was 80%. "
            "Future coverage is not guaranteed."
        )
    )


    # Methodology and limitations
    a1, a2 = st.columns(2, gap="medium")

    with a1:

        st.markdown("**How It Works**")

        st.markdown(
            "**Demand Forecasting:** "
            "Predicts additional occupied rooms using "
            "historical demand, existing bookings, "
            "room rates, booking retention and "
            "calendar patterns."
        )

        st.markdown(
            "**Inventory Assessment:** "
            "Estimates available rooms after adjusting "
            "existing reservations for expected retention."
        )

        st.markdown(
            "**Revenue Optimization:** "
            "Identifies the nightly rate that maximizes "
            "simulated new-booking revenue within "
            "pricing and capacity limits."
        )

    with a2:

        st.markdown("**Limitations & Responsible Use**")

        st.markdown(
            "**Historical Data:** "
            "The model was trained using City Hotel booking data from 2015–2017. "
            "Performance has not been validated for resort hotels or other hotel categories. "
            "Live market conditions, competitor rates "
            "and local events are not included."
        )

        st.markdown(
            "**Pricing Risk:** "
            "Elasticity and expected retention are "
            "user-defined assumptions. Simulated revenue "
            "gains are not guaranteed, and alternative "
            "demand scenarios may produce revenue losses "
            "relative to reference pricing."
        )

        st.markdown(
            "**Forecast Reliability:** "
            "Historical reference rates exceeded the "
            "training range on 78 of 93 held-out test "
            "dates. Use caution with unfamiliar rates "
            "and market conditions."
        )

    # Key business finding
    st.markdown(
        "**Key Finding:** Under default pricing assumptions, "
        "all 185 evaluated stay dates matched a simple 20% "
        "discount strategy. PriceSense can recommend different "
        "rates when room availability or pricing assumptions change."
    )

    st.info(
        "**Human approval required:** Future scenarios "
        "are hypothetical. All recommendations require "
        "managerial review before implementation. "
        "PriceSense does not automatically publish room rates."
    )

    st.caption(
    "Data Citation: Antonio, N., de Almeida, A., & Nunes, L. (2019). "
    "Hotel booking demand datasets. Data in Brief, 22, 41–49."
    "Available on Kaggle: [Hotel Booking Demand Dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)."
    )

# ------------------------------------------------------------
# Application Footer
# ------------------------------------------------------------

st.caption(
    "PriceSense | Student Course Project | "
    "Carnegie Mellon University | Tepper School of Business"
)
