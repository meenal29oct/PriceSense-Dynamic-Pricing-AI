
import json
import hashlib
import traceback

from pathlib import Path
from time import perf_counter
from copy import deepcopy
from dataclasses import replace, asdict
from unittest.mock import patch

import numpy as np
import pandas as pd

import pricing_engine as engine


PACKAGE_DIR = Path(__file__).resolve().parent

EVIDENCE_DIR = PACKAGE_DIR / "evidence"

EVIDENCE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ATOL = 1e-8
RTOL = 0.0

verification_start = perf_counter()

test_records = []
historical_records = []
negative_records = []
scenario_records = []
forecast_records = []
runtime_records = []


def record_test(category, description, passed, detail=""):

    test_records.append({

        "Test ID": f"APP-{len(test_records) + 1:04d}",

        "Category": category,

        "Description": description,

        "Detail": str(detail),

        "Result": "PASS" if bool(passed) else "FAIL"
    })


def numeric_close(actual, expected):

    try:

        return bool(

            np.isclose(

                float(actual),

                float(expected),

                atol=ATOL,

                rtol=RTOL,

                equal_nan=True
            )
        )

    except (TypeError, ValueError, OverflowError):

        return False


def exact_boolean(value):

    if isinstance(value, (bool, np.bool_)):

        return bool(value)

    if isinstance(value, str):

        if value.strip().lower() == "true":

            return True

        if value.strip().lower() == "false":

            return False

    raise ValueError(
        f"Unexpected Boolean representation: {value}"
    )


def read_json(relative_path):

    return json.loads(

        (PACKAGE_DIR / relative_path).read_text(
            encoding="utf-8"
        )
    )


# ------------------------------------------------------------
# A. Independent initialization
# ------------------------------------------------------------

record_test(

    "Initialization",

    "Runtime artifact manifest verified",

    engine.verify_runtime_artifacts()
)

request = read_json(
    "fixtures/representative_request.json"
)

base_inputs = request["user_inputs"]

base_assumptions = engine.PricingAssumptions(
    **request["business_assumptions"]
)

record_test(

    "Initialization",

    "Frozen default assumptions preserved",

    asdict(base_assumptions)
    == asdict(engine.DEFAULT_PRICING_ASSUMPTIONS)
)

record_test(

    "Initialization",

    "Nine approved forecasting predictors",

    len(engine.CANDIDATE_FEATURES) == 9
)

record_test(

    "Initialization",

    "Forecast horizon remains 30 days",

    engine.FORECAST_HORIZON_DAYS == 30
)

record_test(

    "Initialization",

    "Reporting lag remains 45 days",

    engine.REPORTING_LAG_DAYS == 45
)

representative_result = engine.run_pricing_engine(
    base_inputs,
    base_assumptions
)

record_test(

    "Initialization",

    "Representative pricing decision verified",

    representative_result["decision_status"]
    == request["expected_decision_status"]

    and numeric_close(

        representative_result["kpis"]["recommended_price"],

        request["expected_recommended_price"]
    )
)

print("Independent initialization complete.", flush=True)


# ------------------------------------------------------------
# B. Verify original forecasting reference fixtures
# ------------------------------------------------------------

forecast_fixture = pd.read_csv(

    PACKAGE_DIR
    / "fixtures"
    / "prediction_reference_fixture.csv",

    float_precision="round_trip",

    keep_default_na=False
)

assert forecast_fixture["Scenario ID"].is_unique

assert engine.TARGET_COLUMN not in forecast_fixture.columns

record_test(

    "Forecasting",

    "Original forecasting reference contains 18 scenarios",

    len(forecast_fixture) == 18
)

for _, row in forecast_fixture.iterrows():

    scenario_id = row["Scenario ID"]

    predictor_frame = pd.DataFrame([{

        feature: float(row[feature])

        for feature in engine.CANDIDATE_FEATURES
    }])

    try:

        forecast = engine.generate_demand_forecast(
            predictor_frame
        )

        raw_prediction = float(
            forecast["raw_predictions"][0]
        )

        final_prediction = float(
            forecast["predictions"][0]
        )

        expected_raw = float(
            row["Raw Prediction"]
        )

        expected_final = float(
            row["Final Prediction"]
        )

        raw_match = numeric_close(
            raw_prediction,
            expected_raw
        )

        final_match = numeric_close(
            final_prediction,
            expected_final
        )

        support_match = (

            bool(forecast["review_required"])

            == exact_boolean(row["Review Required"])
        )

        expected_warning_text = str(
            row["Warning Features"]
        ).strip()

        expected_warning_features = (

            set()

            if expected_warning_text in ("", "None")

            else {

                feature.strip()

                for feature in expected_warning_text.split(",")

                if feature.strip()
            }
        )

        actual_warning_features = set(
            forecast["warning_features"]
        )

        warning_features_match = (

            actual_warning_features

            == expected_warning_features
        )

        passed = (

            raw_match

            and final_match

            and support_match

            and warning_features_match
        )

        detail = (

            ""

            if passed

            else (

                f"Raw prediction match: {raw_match}; "

                f"Final prediction match: {final_match}; "

                f"Support indicator match: {support_match}; "

                f"Warning features match: {warning_features_match}; "

                f"Expected warning features: "
                f"{sorted(expected_warning_features)}; "

                f"Actual warning features: "
                f"{sorted(actual_warning_features)}; "

                f"Expected raw prediction: {expected_raw}; "

                f"Actual raw prediction: {raw_prediction}; "

                f"Expected final prediction: {expected_final}; "

                f"Actual final prediction: {final_prediction}"
            )
        )

        maximum_difference = max(

            abs(raw_prediction - expected_raw),

            abs(final_prediction - expected_final)
        )

    except Exception as exc:

        passed = False

        maximum_difference = np.nan

        detail = f"{type(exc).__name__}: {exc}"

    forecast_records.append({

        "Scenario ID": scenario_id,

        "Maximum Numeric Difference": maximum_difference,

        "Detail": detail,

        "Result": "PASS" if passed else "FAIL"
    })

    record_test(

        "Forecasting",

        f"Forecast reference: {scenario_id}",

        passed,

        detail
    )

print("Forecasting reference verification complete.", flush=True)


# ------------------------------------------------------------
# C. Historical pricing decision reconciliation
# ------------------------------------------------------------

historical_fixture = pd.read_csv(

    PACKAGE_DIR
    / "fixtures"
    / "historical_pricing_reference.csv"
)

record_test(

    "Historical reconciliation",

    "185 historical pricing fixtures available",

    len(historical_fixture) == 185
)

record_test(

    "Historical reconciliation",

    "92 development and 93 evaluation dates",

    historical_fixture["population"].eq(
        "Development"
    ).sum() == 92

    and historical_fixture["population"].eq(
        "Evaluation"
    ).sum() == 93
)

record_test(

    "Historical reconciliation",

    "Unique historical stay dates",

    historical_fixture["stay_date"].is_unique
)

record_test(

    "Historical reconciliation",

    "Realized demand target excluded",

    engine.TARGET_COLUMN
    not in historical_fixture.columns
)

expected_numeric_fields = [

    column.removeprefix("expected_")

    for column in historical_fixture.columns

    if column.startswith("expected_")

    and column not in [

        "expected_recommended_action",

        "expected_historical_support_review_required"
    ]
]

record_test(

    "Historical reconciliation",

    "Expected numerical comparison fields available",

    len(expected_numeric_fields) > 0
)

for index, row in historical_fixture.iterrows():

    user_inputs = {

        "stay_date": str(row["stay_date"]),

        "rooms_on_books": int(
            row["rooms_on_books"]
        ),

        "historical_demand_7d": float(
            row["historical_demand_7d"]
        ),

        "historical_demand_30d": float(
            row["historical_demand_30d"]
        ),

        "historical_adr_30d": float(
            row["historical_adr_30d"]
        ),

        "historical_retention_rate": float(
            row["historical_retention_rate"]
        )
    }

    start_time = perf_counter()

    mismatches = []

    numeric_differences = []

    try:

        result = engine.run_pricing_engine(

            user_inputs,

            base_assumptions
        )

        recommendation = result["recommendation"]

        for field in expected_numeric_fields:

            if field not in recommendation:

                mismatches.append(
                    f"Missing output: {field}"
                )

                continue

            actual = recommendation[field]

            expected = row[f"expected_{field}"]

            if not numeric_close(actual, expected):

                mismatches.append(field)

            if (

                np.isfinite(float(actual))

                and np.isfinite(float(expected))
            ):

                numeric_differences.append(

                    abs(float(actual) - float(expected))
                )

        action_match = (

            recommendation["recommended_action"]

            == row["expected_recommended_action"]
        )

        support_match = (

            bool(

                recommendation[
                    "historical_support_review_required"
                ]
            )

            == exact_boolean(

                row[
                    "expected_historical_support_review_required"
                ]
            )
        )

        if not action_match:

            mismatches.append("Recommended action")

        if not support_match:

            mismatches.append("Historical support warning")

        if not result["validation"]["Result"].eq(
            "PASS"
        ).all():

            mismatches.append("Internal engine validation")

        if result["human_pricing_review_required"] is not True:

            mismatches.append("Human review policy")

        if result["automatic_price_execution_authorized"] is not False:

            mismatches.append("Automatic execution policy")

        passed = len(mismatches) == 0

        maximum_difference = max(

            numeric_differences,

            default=0.0
        )

    except Exception as exc:

        passed = False

        maximum_difference = np.nan

        mismatches.append(

            f"{type(exc).__name__}: {exc}"
        )

    elapsed_seconds = perf_counter() - start_time

    historical_records.append({

        "Population": row["population"],

        "Stay Date": row["stay_date"],

        "Compared Numeric Fields": len(
            expected_numeric_fields
        ),

        "Maximum Numeric Difference": maximum_difference,

        "Mismatches": "; ".join(mismatches),

        "Runtime Seconds": elapsed_seconds,

        "Result": "PASS" if passed else "FAIL"
    })

    runtime_records.append({

        "Stay Date": row["stay_date"],

        "Runtime Seconds": elapsed_seconds
    })

    record_test(

        "Historical reconciliation",

        f"Pricing decision: {row['stay_date']}",

        passed,

        "; ".join(mismatches)
    )

    if (index + 1) % 25 == 0:

        print(

            f"Historical decisions verified: "

            f"{index + 1}/{len(historical_fixture)}",

            flush=True
        )

print("Historical reconciliation complete.", flush=True)


# ------------------------------------------------------------
# D. Invalid user-input tests
# ------------------------------------------------------------

invalid_user_cases = [

    (
        "Malformed stay date",
        {"stay_date": "invalid-date"},
        "date"
    ),

    (
        "Impossible calendar date",
        {"stay_date": "2017-02-30"},
        "date"
    ),

    (
        "Missing stay date value",
        {"stay_date": None},
        "date"
    ),

    (
        "Negative bookings",
        {"rooms_on_books": -1},
        "existing reservations"
    ),

    (
        "Fractional bookings",
        {"rooms_on_books": 12.5},
        "existing reservations"
    ),

    (
        "Boolean bookings",
        {"rooms_on_books": True},
        "existing reservations"
    ),

    (
        "Text bookings",
        {"rooms_on_books": "100"},
        "existing reservations"
    ),

    (
        "Negative seven-day demand",
        {"historical_demand_7d": -10.0},
        "demand"
    ),

    (
        "Negative thirty-day demand",
        {"historical_demand_30d": -10.0},
        "demand"
    ),

    (
        "Missing demand value",
        {"historical_demand_7d": None},
        "demand"
    ),

    (
        "NaN historical demand",
        {"historical_demand_7d": float("nan")},
        "demand"
    ),

    (
        "Infinite historical demand",
        {"historical_demand_30d": float("inf")},
        "demand"
    ),

    (
        "Zero historical ADR",
        {"historical_adr_30d": 0.0},
        "adr"
    ),

    (
        "Negative historical ADR",
        {"historical_adr_30d": -100.0},
        "adr"
    ),

    (
        "Retention below zero",
        {"historical_retention_rate": -0.1},
        "retention"
    ),

    (
        "Retention above one",
        {"historical_retention_rate": 1.1},
        "retention"
    ),

    (
        "Retention supplied as percentage",
        {"historical_retention_rate": 85.0},
        "retention"
    ),

    (
        "Combined invalid inputs",
        {
            "rooms_on_books": -10,
            "historical_adr_30d": 0.0,
            "historical_retention_rate": 2.0
        },
        None
    )
]


def run_negative_case(

    description,

    inputs,

    assumptions,

    expected_keyword=None
):

    rejected = False

    message = ""

    unexpected_exception = False

    # Patch the actual exported model's predict method.
    # Invalid requests must not reach ML inference.

    with patch.object(

        engine.forecasting_model,

        "predict",

        side_effect=AssertionError(
            "Invalid request reached ML inference."
        )

    ) as inference_mock:

        try:

            engine.run_pricing_engine(

                inputs,

                assumptions
            )

        except (ValueError, TypeError) as exc:

            rejected = True

            message = str(exc)

        except Exception as exc:

            unexpected_exception = True

            message = (

                f"{type(exc).__name__}: {exc}"
            )

        inference_calls = inference_mock.call_count

    message_present = bool(message.strip())

    # Match case-insensitively and normalize underscores
    # used in internal field names.

    normalized_message = message.lower().replace(
        "_", " "
    )

    keyword_match = (

        expected_keyword is None

        or expected_keyword.lower()
        in normalized_message
    )

    passed = (

        rejected

        and not unexpected_exception

        and inference_calls == 0

        and message_present

        and keyword_match
    )

    negative_records.append({

        "Scenario": description,

        "Input Rejected": rejected,

        "Validation Message": message,

        "Expected Message Keyword": expected_keyword,

        "Message Match": keyword_match,

        "Inference Calls": inference_calls,

        "Unexpected Exception": unexpected_exception,

        "Result": "PASS" if passed else "FAIL"
    })

    record_test(

        "Invalid request",

        description,

        passed,

        message
    )


for description, changes, keyword in invalid_user_cases:

    inputs = {

        **base_inputs,

        **changes
    }

    run_negative_case(

        description,

        inputs,

        base_assumptions,

        keyword
    )


# ------------------------------------------------------------
# E. Missing and malformed request tests
# ------------------------------------------------------------

for field in base_inputs:

    missing_inputs = {

        key: value

        for key, value in base_inputs.items()

        if key != field
    }

    run_negative_case(

        f"Missing required input: {field}",

        missing_inputs,

        base_assumptions
    )

for description, malformed_inputs in [

    ("Null request", None),

    ("List request", []),

    ("String request", "invalid"),

    ("Empty request", {}),

    (

        "Unexpected input field",

        {

            **base_inputs,

            "unexpected_field": 100
        }
    )
]:

    run_negative_case(

        description,

        malformed_inputs,

        base_assumptions
    )


# ------------------------------------------------------------
# F. Invalid business assumptions
# ------------------------------------------------------------

invalid_assumption_cases = [

    (
        "Zero hotel capacity",
        {"hotel_capacity": 0}
    ),

    (
        "Negative hotel capacity",
        {"hotel_capacity": -100}
    ),

    (
        "Fractional hotel capacity",
        {"hotel_capacity": 250.5}
    ),

    (
        "Boolean hotel capacity",
        {"hotel_capacity": True}
    ),

    (
        "Positive price elasticity",
        {"price_elasticity": 1.5}
    ),

    (
        "Nonfinite price elasticity",
        {"price_elasticity": float("inf")}
    ),

    (
        "Zero minimum multiplier",
        {"minimum_price_multiplier": 0.0}
    ),

    (
        "Reversed price bounds",
        {
            "minimum_price_multiplier": 1.2,
            "maximum_price_multiplier": 0.8
        }
    ),

    (
        "Reference price excluded",
        {"maximum_price_multiplier": 0.9}
    ),

    (
        "Zero price increment",
        {"price_increment": 0.0}
    ),

    (
        "Negative price increment",
        {"price_increment": -1.0}
    ),

    (
        "Excessive candidate grid",
        {"price_increment": 1e-12}
    )
]

for description, changes in invalid_assumption_cases:

    invalid_assumptions = replace(

        base_assumptions,

        **changes
    )

    run_negative_case(

        description,

        base_inputs.copy(),

        invalid_assumptions
    )

run_negative_case(

    "Dictionary instead of PricingAssumptions",

    base_inputs.copy(),

    asdict(base_assumptions)
)

print("Invalid request verification complete.", flush=True)


# ------------------------------------------------------------
# G. Positive, boundary and combined scenarios
# ------------------------------------------------------------

positive_cases = [

    (

        "Default pricing decision",

        {},

        {},

        "actionable"
    ),

    (

        "Price-insensitive demand",

        {},

        {"price_elasticity": 0.0},

        "increase"
    ),

    (

        "Unit elasticity",

        {},

        {"price_elasticity": -1.0},

        "maintain"
    ),

    (

        "More elastic demand",

        {},

        {

            "price_elasticity": -2.0,

            "hotel_capacity": 300
        },

        "valid"
    ),

    (

        "Fixed reference price",

        {},

        {

            "minimum_price_multiplier": 1.0,

            "maximum_price_multiplier": 1.0
        },

        "maintain"
    ),

    (

        "Zero existing bookings",

        {"rooms_on_books": 0},

        {},

        "valid"
    ),

    (

        "Zero retention",

        {"historical_retention_rate": 0.0},

        {},

        "valid"
    ),

    (

        "Full retention",

        {"historical_retention_rate": 1.0},

        {},

        "valid"
    ),

    (

        "Exactly full hotel",

        {

            "rooms_on_books": 250,

            "historical_retention_rate": 1.0
        },

        {"hotel_capacity": 250},

        "blocked"
    ),

    (

        "Expected capacity conflict",

        {

            "rooms_on_books": 300,

            "historical_retention_rate": 1.0
        },

        {"hotel_capacity": 250},

        "blocked"
    ),

    (

        "Booking exposure without expected conflict",

        {

            "rooms_on_books": 300,

            "historical_retention_rate": 0.5
        },

        {"hotel_capacity": 250},

        "booking_warning"
    ),

    (

        "Historical ADR outside training support",

        {"historical_adr_30d": 150.0},

        {},

        "support_warning"
    ),

    (

        "Combined high bookings and limited capacity",

        {

            "rooms_on_books": 240,

            "historical_retention_rate": 0.95,

            "historical_adr_30d": 150.0
        },

        {

            "hotel_capacity": 230,

            "price_elasticity": -2.0
        },

        "support_warning"
    ),

    (

        "Leap-year calendar input",

        {"stay_date": "2028-02-29"},

        {},

        "valid"
    ),

    (

        "Year-boundary calendar input",

        {"stay_date": "2027-01-01"},

        {},

        "valid"
    )
]

for description, input_changes, assumption_changes, expectation in (
    positive_cases
):

    inputs = {

        **base_inputs,

        **input_changes
    }

    assumptions = replace(

        base_assumptions,

        **assumption_changes
    )

    detail = ""

    try:

        result = engine.run_pricing_engine(

            inputs,

            assumptions
        )

        recommendation = result["recommendation"]

        kpis = result["kpis"]

        action = recommendation["recommended_action"]

        actionable = bool(
            recommendation["actionable_recommendation"]
        )

        candidates = result["candidate_simulation"]

        expected_condition = True

        if expectation == "actionable":

            expected_condition = actionable

        elif expectation == "increase":

            expected_condition = (

                action == "Increase price"
            )

        elif expectation == "maintain":

            expected_condition = (

                action == "Maintain reference price"
            )

        elif expectation == "blocked":

            expected_condition = (

                not actionable

                and kpis["recommended_price"] is None

                and numeric_close(

                    kpis["expected_additional_sales"],

                    0.0
                )
            )

        elif expectation == "booking_warning":

            expected_condition = bool(

                recommendation["booking_exposure_warning"]
            )

        elif expectation == "support_warning":

            expected_condition = bool(

                recommendation[
                    "historical_support_review_required"
                ]
            )

        capacity_compliant = (

            candidates[
                "baseline_expected_additional_sales"
            ]

            <= candidates["available_inventory"] + ATOL

        ).all()

        price_compliant = True

        if actionable:

            price_compliant = (

                recommendation["minimum_permitted_price"]
                - ATOL

                <= float(kpis["recommended_price"])

                <= recommendation["maximum_permitted_price"]
                + ATOL
            )

        passed = (

            expected_condition

            and capacity_compliant

            and price_compliant

            and result["validation"]["Result"].eq(
                "PASS"
            ).all()

            and result["human_pricing_review_required"]
                is True

            and result["automatic_price_execution_authorized"]
                is False
        )

        scenario_records.append({

            "Scenario": description,

            "Expected Behavior": expectation,

            "Recommended Action": action,

            "Reference Price": kpis["reference_price"],

            "Recommended Price": kpis["recommended_price"],

            "Available Inventory": kpis["available_inventory"],

            "Expected Additional Sales":

                kpis["expected_additional_sales"],

            "Simulated Revenue Change":

                kpis["simulated_revenue_change"],

            "Historical Support Warning":

                recommendation[
                    "historical_support_review_required"
                ],

            "Capacity Compliant": capacity_compliant,

            "Price Compliant": price_compliant,

            "Detail": detail,

            "Result": "PASS" if passed else "FAIL"
        })

    except Exception as exc:

        passed = False

        detail = f"{type(exc).__name__}: {exc}"

        scenario_records.append({

            "Scenario": description,

            "Expected Behavior": expectation,

            "Detail": detail,

            "Result": "FAIL"
        })

    record_test(

        "Positive and boundary scenarios",

        description,

        passed,

        detail
    )

print("Positive and boundary scenarios complete.", flush=True)


# ------------------------------------------------------------
# H. Benchmark guardrail verification
# ------------------------------------------------------------

benchmark_cases = [

    (

        "Default price bounds",

        base_assumptions
    ),

    (

        "Fixed reference price",

        replace(

            base_assumptions,

            minimum_price_multiplier=1.0,

            maximum_price_multiplier=1.0
        )
    ),

    (

        "Narrow price bounds",

        replace(

            base_assumptions,

            minimum_price_multiplier=0.95,

            maximum_price_multiplier=1.05
        )
    ),

    (

        "Discount-only price bounds",

        replace(

            base_assumptions,

            minimum_price_multiplier=0.8,

            maximum_price_multiplier=1.0
        )
    ),

    (

        "Premium-only price bounds",

        replace(

            base_assumptions,

            minimum_price_multiplier=1.0,

            maximum_price_multiplier=1.2
        )
    )
]

for description, assumptions in benchmark_cases:

    result = engine.run_pricing_engine(

        base_inputs.copy(),

        assumptions
    )

    benchmark = result["benchmark_comparison"]

    available = benchmark.loc[

        benchmark["benchmark_available"].eq(True)
    ]

    reference_price = result["kpis"]["reference_price"]

    minimum_price = (

        reference_price

        * assumptions.minimum_price_multiplier
    )

    maximum_price = (

        reference_price

        * assumptions.maximum_price_multiplier
    )

    bounds_respected = (

        available["evaluated_price"].ge(
            minimum_price - ATOL
        ).all()

        and available["evaluated_price"].le(
            maximum_price + ATOL
        ).all()
    )

    reference_available = benchmark.loc[

        benchmark["strategy"].eq("Reference pricing"),

        "benchmark_available"

    ].eq(True).all()

    unavailable = benchmark.loc[

        benchmark["benchmark_available"].eq(False)
    ]

    statuses_present = unavailable[
        "benchmark_status"
    ].fillna("").astype(str).str.strip().ne("").all()

    record_test(

        "Benchmark guardrails",

        description,

        bounds_respected

        and reference_available

        and statuses_present

        and len(benchmark) == 15

        and len(available) > 0
    )


# ------------------------------------------------------------
# I. Repeatability and immutability
# ------------------------------------------------------------

first_result = engine.run_pricing_engine(

    base_inputs.copy(),

    base_assumptions
)

second_result = engine.run_pricing_engine(

    base_inputs.copy(),

    base_assumptions
)

for component in [

    "validated_input",

    "candidate_simulation",

    "scenario_evaluations",

    "benchmark_comparison",

    "validation"
]:

    try:

        pd.testing.assert_frame_equal(

            first_result[component],

            second_result[component],

            check_exact=False,

            atol=ATOL,

            rtol=RTOL,

            check_dtype=True
        )

        # Integer and Boolean columns must remain exact.

        for column in first_result[component].columns:

            series = first_result[component][column]

            if (

                pd.api.types.is_integer_dtype(series)

                or pd.api.types.is_bool_dtype(series)
            ):

                pd.testing.assert_series_equal(

                    series,

                    second_result[component][column],

                    check_exact=True
                )

        passed = True

        detail = ""

    except AssertionError as exc:

        passed = False

        detail = str(exc)

    record_test(

        "Repeatability",

        f"Repeated {component}",

        passed,

        detail
    )


def compare_kpis(first, second):

    if first.keys() != second.keys():

        return False

    for key in first:

        a = first[key]

        b = second[key]

        if isinstance(a, (bool, np.bool_)):

            if not isinstance(b, (bool, np.bool_)):

                return False

            if bool(a) != bool(b):

                return False

        elif a is None or b is None:

            if not (a is None and b is None):

                return False

        elif isinstance(a, (int, np.integer)):

            if not isinstance(b, (int, np.integer)):

                return False

            if a != b:

                return False

        elif isinstance(a, (float, np.floating)):

            if not numeric_close(a, b):

                return False

        elif a != b:

            return False

    return True


record_test(

    "Repeatability",

    "Repeated application KPIs",

    compare_kpis(

        first_result["kpis"],

        second_result["kpis"]
    )
)

record_test(

    "Repeatability",

    "Repeated warning messages",

    first_result["warnings"]

    == second_result["warnings"]
)

record_test(

    "Repeatability",

    "Repeated business interpretation",

    first_result["interpretation"]

    == second_result["interpretation"]
)

candidate_snapshot = second_result[
    "candidate_simulation"
].copy(deep=True)

kpi_snapshot = deepcopy(
    second_result["kpis"]
)

first_result["candidate_simulation"].loc[

    :, "candidate_price"

] = -999.0

first_result["kpis"]["reference_price"] = -999.0

third_result = engine.run_pricing_engine(

    base_inputs.copy(),

    base_assumptions
)

try:

    pd.testing.assert_frame_equal(

        second_result["candidate_simulation"],

        candidate_snapshot,

        check_exact=True
    )

    pd.testing.assert_frame_equal(

        third_result["candidate_simulation"],

        candidate_snapshot,

        check_exact=False,

        atol=ATOL,

        rtol=RTOL
    )

    immutability_passed = (

        second_result["kpis"] == kpi_snapshot

        and compare_kpis(

            third_result["kpis"],

            kpi_snapshot
        )
    )

except AssertionError:

    immutability_passed = False

record_test(

    "Immutability",

    "Returned results cannot alter later pricing decisions",

    immutability_passed
)

input_snapshot = deepcopy(base_inputs)

assumption_snapshot = asdict(base_assumptions)

engine.run_pricing_engine(

    base_inputs,

    base_assumptions
)

record_test(

    "Immutability",

    "Original user inputs remain unchanged",

    base_inputs == input_snapshot
)

record_test(

    "Immutability",

    "Original business assumptions remain unchanged",

    asdict(base_assumptions) == assumption_snapshot
)


# ------------------------------------------------------------
# J. Final artifact integrity
# ------------------------------------------------------------

record_test(

    "Artifact integrity",

    "Runtime artifact checksums remain unchanged",

    engine.verify_runtime_artifacts()
)

record_test(

    "Artifact integrity",

    "Default business assumptions remain unchanged",

    asdict(engine.DEFAULT_PRICING_ASSUMPTIONS)

    == request["business_assumptions"]
)


# ------------------------------------------------------------
# K. Consolidate independent verification evidence
# ------------------------------------------------------------

test_report = pd.DataFrame(test_records)

historical_report = pd.DataFrame(historical_records)

negative_report = pd.DataFrame(negative_records)

scenario_report = pd.DataFrame(scenario_records)

forecast_report = pd.DataFrame(forecast_records)

runtime_report = pd.DataFrame(runtime_records)

summary_report = (

    test_report.assign(

        Passed=test_report["Result"].eq("PASS"),

        Failed=test_report["Result"].eq("FAIL")
    )

    .groupby("Category", as_index=False)

    .agg(

        Tests=("Result", "size"),

        Passed=("Passed", "sum"),

        Failed=("Failed", "sum")
    )
)

reports = {

    "standalone_verification_tests": test_report,

    "standalone_verification_summary": summary_report,

    "standalone_historical_reconciliation": historical_report,

    "standalone_invalid_request_tests": negative_report,

    "standalone_positive_boundary_tests": scenario_report,

    "standalone_forecast_reconciliation": forecast_report,

    "standalone_runtime_performance": runtime_report
}

for name, report in reports.items():

    report.to_csv(

        EVIDENCE_DIR / f"{name}.csv",

        index=False
    )

failed_tests = test_report.loc[

    test_report["Result"].ne("PASS")
]

verification_summary = {

    "total_tests": int(len(test_report)),

    "passed_tests": int(
        test_report["Result"].eq("PASS").sum()
    ),

    "failed_tests": int(len(failed_tests)),

    "historical_dates_verified": int(
        historical_report["Result"].eq("PASS").sum()
    ),

    "historical_fixture_count": int(
        len(historical_report)
    ),

    "forecast_fixtures_verified": int(
        forecast_report["Result"].eq("PASS").sum()
    ),

    "invalid_requests_tested": int(
        len(negative_report)
    ),

    "invalid_requests_passed": int(
        negative_report["Result"].eq("PASS").sum()
    ),

    "invalid_requests_reaching_inference": int(
        negative_report["Inference Calls"].sum()
    ),

    "positive_boundary_scenarios": int(
        len(scenario_report)
    ),

    "positive_boundary_scenarios_passed": int(
        scenario_report["Result"].eq("PASS").sum()
    ),

    "maximum_historical_numeric_difference": float(

        historical_report[
            "Maximum Numeric Difference"
        ].max()
    ),

    "average_runtime_seconds": float(

        runtime_report[
            "Runtime Seconds"
        ].mean()
    ),

    "p95_runtime_seconds": float(

        runtime_report[
            "Runtime Seconds"
        ].quantile(0.95)
    ),

    "total_verification_seconds": float(

        perf_counter() - verification_start
    ),

    "standalone_verification_passed": bool(

        failed_tests.empty
    ),

    "clean_environment_installation_verified": False,

    "application_user_interface_tested": False,

    "production_deployment_ready": False
}

(EVIDENCE_DIR / "standalone_verification_summary.json").write_text(

    json.dumps(

        verification_summary,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nStandalone verification summary:")

print(summary_report.to_string(index=False))

if not failed_tests.empty:

    print("\nFAILED TESTS:")

    print(failed_tests.to_string(index=False))

    raise AssertionError(

        f"{len(failed_tests)} standalone tests failed."
    )

assert verification_summary[
    "historical_dates_verified"
] == 185

assert verification_summary[
    "forecast_fixtures_verified"
] == 18

assert verification_summary[
    "invalid_requests_reaching_inference"
] == 0

print("\nSTANDALONE_FULL_VERIFICATION_PASS")
