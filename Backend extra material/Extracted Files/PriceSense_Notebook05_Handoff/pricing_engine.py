"""
PriceSense - Dynamic Pricing AI

Standalone decision-support engine.

Hotel scope: City Hotel.
Forecast horizon: 30 days.

This engine generates conditional pricing recommendations.
It does not retrain models or execute prices.

Human pricing review is mandatory.
"""

import json
import re
import hashlib
import platform

from pathlib import Path
from datetime import date, datetime
from dataclasses import dataclass, asdict, replace
from numbers import Real, Integral
from importlib.metadata import version

import numpy as np
import pandas as pd
import joblib

import forecasting_policies

PACKAGE_DIR = Path(__file__).resolve().parent

ARTIFACT_DIR = PACKAGE_DIR / "artifacts"


def _read_artifact(filename):

    path = ARTIFACT_DIR / filename

    if not path.is_file():

        raise FileNotFoundError(
            f"Required PriceSense artifact missing: {filename}"
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def _sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as stream:

        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def verify_runtime_artifacts():

    manifest_path = (
        PACKAGE_DIR / "runtime_manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    for artifact in manifest["artifacts"]:

        relative_path = Path(artifact["path"])

        if (
            relative_path.is_absolute()
            or ".." in relative_path.parts
        ):

            raise RuntimeError(
                "Unsafe artifact manifest path."
            )

        path = PACKAGE_DIR / relative_path

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing artifact: {relative_path}"
            )

        if path.stat().st_size != artifact["size_bytes"]:

            raise RuntimeError(
                f"Artifact size mismatch: {relative_path}"
            )

        if _sha256(path) != artifact["sha256"]:

            raise RuntimeError(
                f"Artifact checksum mismatch: {relative_path}"
            )

    return True


# Verify the trusted application package before loading
# the serialized forecasting model.

verify_runtime_artifacts()

feature_schema = _read_artifact(
    "feature_schema.json"
)

model_metadata = _read_artifact(
    "model_metadata.json"
)

uncertainty_policy = _read_artifact(
    "forecast_uncertainty_policy.json"
)

predictor_support_policy = _read_artifact(
    "predictor_support_policy.json"
)

business_configuration = _read_artifact(
    "business_assumptions.json"
)

environment_metadata = _read_artifact(
    "environment_metadata.json"
)

# Fail explicitly if the model environment differs.

for package_name, expected_version in (
    environment_metadata["package_versions"].items()
):

    actual_version = version(package_name)

    if actual_version != expected_version:

        raise RuntimeError(

            f"Dependency version mismatch for {package_name}: "

            f"expected {expected_version}, "

            f"found {actual_version}."
        )

CANDIDATE_FEATURES = list(
    feature_schema["predictor_order"]
)

TARGET_COLUMN = feature_schema["target_column"]

LOWER_DEMAND_ADJUSTMENT = float(
    uncertainty_policy["lower_demand_adjustment"]
)

UPPER_DEMAND_ADJUSTMENT = float(
    uncertainty_policy["upper_demand_adjustment"]
)

EMPIRICAL_TEST_COVERAGE = float(
    uncertainty_policy["empirical_held_out_coverage_pct"]
)

SELECTED_TEST_MAE = float(
    model_metadata["held_out_mae"]
)

training_range_lookup = (
    predictor_support_policy["reference_ranges"]
)

# Load only the trusted, verified project model.

forecasting_model = joblib.load(

    ARTIFACT_DIR
    / "pricesense_demand_model.joblib"
)


PROJECT_NAME = 'PriceSense - Dynamic Pricing AI'
HOTEL_SCOPE = 'City Hotel'
FORECAST_HORIZON_DAYS = 30
REPORTING_LAG_DAYS = 45
NUMERIC_ATOL = 1e-08
NUMERIC_RTOL = 0.0
CURRENCY_LABEL = 'Source currency units'
MAX_CANDIDATE_PRICES = 10001
PRICING_IDENTIFIER_COLUMNS = ['stay_date', 'decision_date']
INVENTORY_INPUT_COLUMNS = ['rooms_on_books', 'historical_retention_rate', 'lower_demand', 'baseline_demand', 'upper_demand']
PRICE_RESPONSE_REQUIRED_COLUMNS = ['pricing_population', 'stay_date', 'decision_date', 'reference_price', 'lower_demand', 'baseline_demand', 'upper_demand', 'available_inventory', 'expected_retained_reservations', 'assumed_hotel_capacity', 'booking_exposure_warning', 'expected_capacity_conflict', 'no_available_inventory', 'pricing_recommendation_eligible', 'historical_support_review_required', 'human_pricing_review_required']
PRICE_RESPONSE_SCENARIOS = ('lower', 'baseline', 'upper')
REVENUE_REQUIRED_COLUMNS = ['pricing_population', 'stay_date', 'decision_date', 'candidate_price', 'reference_price', 'is_reference_price', 'available_inventory', 'expected_retained_reservations', 'assumed_hotel_capacity', 'expected_capacity_conflict', 'no_available_inventory', 'pricing_recommendation_eligible', 'historical_support_review_required', 'human_pricing_review_required', 'lower_price_adjusted_demand', 'baseline_price_adjusted_demand', 'upper_price_adjusted_demand']
REVENUE_SCENARIOS = ('lower', 'baseline', 'upper')
OPTIMIZATION_REQUIRED_COLUMNS = ['pricing_population', 'stay_date', 'decision_date', 'candidate_price', 'reference_price', 'is_reference_price', 'available_inventory', 'expected_retained_reservations', 'assumed_hotel_capacity', 'expected_capacity_conflict', 'no_available_inventory', 'pricing_recommendation_eligible', 'historical_support_review_required', 'human_pricing_review_required', 'lower_price_adjusted_demand', 'baseline_price_adjusted_demand', 'upper_price_adjusted_demand', 'lower_expected_additional_sales', 'lower_incremental_revenue', 'lower_reference_revenue', 'lower_revenue_change', 'lower_revenue_change_pct', 'lower_revenue_change_pct_defined', 'lower_price_adjusted_inventory_constrained', 'baseline_expected_additional_sales', 'baseline_incremental_revenue', 'baseline_reference_revenue', 'baseline_revenue_change', 'baseline_revenue_change_pct', 'baseline_revenue_change_pct_defined', 'baseline_price_adjusted_inventory_constrained', 'upper_expected_additional_sales', 'upper_incremental_revenue', 'upper_reference_revenue', 'upper_revenue_change', 'upper_revenue_change_pct', 'upper_revenue_change_pct_defined', 'upper_price_adjusted_inventory_constrained']
OPTIMIZATION_REVENUE_ATOL = 1e-08
OPTIMIZATION_REVENUE_RTOL = 0.0
OPTIMIZATION_SCENARIOS = ('lower', 'baseline', 'upper')
BENCHMARK_STRATEGIES = {'Reference pricing': 1.0, 'Uniform 10% discount': 0.9, 'Uniform 20% discount': 0.8, 'Uniform 10% premium': 1.1, 'PriceSense optimization': None}
BUSINESS_VALUE_SCENARIOS = ('lower', 'baseline', 'upper')
ROBUSTNESS_ATOL = 1e-08
ROBUSTNESS_SCENARIOS = ('lower', 'baseline', 'upper')
ENGINE_SCHEMA_VERSION = '1.0.0'
ENGINE_ATOL = 1e-08
ENGINE_REQUIRED_USER_INPUTS = ['stay_date', 'rooms_on_books', 'historical_demand_7d', 'historical_demand_30d', 'historical_adr_30d', 'historical_retention_rate']


@dataclass(frozen=True)
class PricingAssumptions:
    hotel_capacity: int = 250
    price_elasticity: float = -1.5
    minimum_price_multiplier: float = 0.8
    maximum_price_multiplier: float = 1.2
    price_increment: float = 1.0


PRICING_INPUT_COLUMNS = (

    PRICING_IDENTIFIER_COLUMNS
    + CANDIDATE_FEATURES
)

DEFAULT_PRICING_ASSUMPTIONS = PricingAssumptions(

    **business_configuration["default_assumptions"]
)


def generate_demand_forecast(predictor_frame):
    """
    Generate validated additional occupied-room forecasts.

    This function does not estimate price elasticity,
    optimize prices or apply hotel capacity constraints.
    """

    validated = (
        forecasting_policies.validate_predictor_frame(
            predictor_frame
        )
    )

    support_report = (
        forecasting_policies.assess_predictor_support(
            validated,
            training_range_lookup
        )
    )

    raw_predictions = forecasting_model.predict(
        validated[CANDIDATE_FEATURES]
    )

    prediction_result = (
        forecasting_policies
        .apply_nonnegative_prediction_policy(
            raw_predictions
        )
    )

    warning_features = support_report.loc[

        support_report["Review Required"],

        "Feature"

    ].tolist()

    return {

        "validated_input": validated,

        "raw_predictions":
            prediction_result["raw_predictions"],

        "predictions":
            prediction_result["predictions"],

        "support_report": support_report,

        "review_required":
            bool(warning_features),

        "warning_features":
            warning_features
    }


def validate_pricing_population(
    population,
    population_name,
    expected_observations=None
):
    """
    Validate a historical decision-time pricing population.

    Returns only approved identifiers and forecasting
    predictors. No realized outcomes are retained.
    """

    if not isinstance(population, pd.DataFrame):

        raise TypeError(
            "Pricing population must be a DataFrame."
        )

    if population.empty:

        raise ValueError(
            f"{population_name}: population is empty."
        )

    if population.columns.duplicated().any():

        raise ValueError(
            f"{population_name}: duplicate column names."
        )

    missing_columns = [
        column
        for column in PRICING_INPUT_COLUMNS
        if column not in population.columns
    ]

    if missing_columns:

        raise ValueError(
            f"{population_name}: missing required "
            f"columns {missing_columns}."
        )

    if (
        expected_observations is not None
        and len(population) != expected_observations
    ):

        raise ValueError(
            f"{population_name}: expected "
            f"{expected_observations} observations, "
            f"received {len(population)}."
        )

    # Validate hotel scope when explicitly present.

    if "hotel" in population.columns:

        if not population["hotel"].eq(
            HOTEL_SCOPE
        ).all():

            raise ValueError(
                f"{population_name}: unsupported "
                "hotel segment."
            )

    # Explicit allowlist prevents outcome leakage.

    validated = population[
        PRICING_INPUT_COLUMNS
    ].copy(deep=True)

    # Validate date identifiers.

    for column in PRICING_IDENTIFIER_COLUMNS:

        try:

            validated[column] = pd.to_datetime(
                validated[column],
                errors="raise"
            )

        except (ValueError, TypeError) as error:

            raise ValueError(
                f"{population_name}: invalid {column}."
            ) from error

        if validated[column].isna().any():

            raise ValueError(
                f"{population_name}: missing {column}."
            )

        if validated[column].dt.tz is not None:

            raise ValueError(
                f"{population_name}: timezone-aware "
                f"{column} is not supported."
            )

        if not validated[column].eq(
            validated[column].dt.normalize()
        ).all():

            raise ValueError(
                f"{population_name}: {column} must "
                "represent a calendar date."
            )

    if validated["stay_date"].duplicated().any():

        raise ValueError(
            f"{population_name}: duplicate stay dates."
        )

    # Enforce the approved decision horizon.

    observed_horizon = (

        validated["stay_date"]
        - validated["decision_date"]

    ).dt.days

    if not observed_horizon.eq(
        FORECAST_HORIZON_DAYS
    ).all():

        raise ValueError(
            f"{population_name}: every decision date "
            "must be exactly 30 days before stay date."
        )

    # Reuse the approved forecasting validator.

    validated_predictors = (
        forecasting_policies.validate_predictor_frame(
            validated[CANDIDATE_FEATURES]
        )
    )

    validated[CANDIDATE_FEATURES] = (
        validated_predictors
    )

    # Verify calendar features against the stay date.

    expected_calendar = pd.DataFrame({

        "day_of_week":
            validated["stay_date"].dt.dayofweek,

        "month":
            validated["stay_date"].dt.month,

        "is_weekend":
            (
                validated["stay_date"].dt.dayofweek >= 5
            ).astype(int),

        "day_of_year":
            validated["stay_date"].dt.dayofyear

    }, index=validated.index)

    for column in expected_calendar.columns:

        if not np.array_equal(

            validated[column].to_numpy(),

            expected_calendar[column].to_numpy()

        ):

            raise ValueError(
                f"{population_name}: {column} "
                "does not match the stay date."
            )

    validated = (
        validated
        .sort_values("stay_date")
        .reset_index(drop=True)
    )

    return validated


def build_pricing_input(
    stay_date,
    rooms_on_books,
    historical_demand_7d,
    historical_demand_30d,
    historical_adr_30d,
    historical_retention_rate
):
    """
    Construct one validated pricing observation.

    Calendar predictors and decision date are derived
    automatically from the selected stay date.

    Retention is represented internally as a proportion
    between 0 and 1.

    Historical support warnings are handled separately
    from invalid input rejection.
    """

    # Validate the selected stay date.

    if not isinstance(
        stay_date,
        (str, date, datetime, pd.Timestamp)
    ):

        raise ValueError(
            "Select a valid stay date."
        )

    if isinstance(stay_date, str):

        if not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}",
            stay_date
        ):

            raise ValueError(
                "Enter the stay date in YYYY-MM-DD format."
            )

    try:

        selected_date = pd.Timestamp(stay_date)

    except (ValueError, TypeError, OverflowError) as error:

        raise ValueError(
            "Select a valid calendar stay date."
        ) from error

    if pd.isna(selected_date):

        raise ValueError(
            "Stay date is required."
        )

    if selected_date.tz is not None:

        raise ValueError(
            "Stay date must not contain timezone information."
        )

    if selected_date != selected_date.normalize():

        raise ValueError(
            "Select a calendar date without a time component."
        )

    try:

        decision_date = (
            selected_date
            - pd.Timedelta(days=FORECAST_HORIZON_DAYS)
        )

    except (ValueError, OverflowError) as error:

        raise ValueError(
            "Stay date is outside the supported date range."
        ) from error

    # Validate user-entered business values.

    numeric_inputs = {

        "rooms_on_books": (
            rooms_on_books,
            "Existing reservations"
        ),

        "historical_demand_7d": (
            historical_demand_7d,
            "Historical 7-day demand"
        ),

        "historical_demand_30d": (
            historical_demand_30d,
            "Historical 30-day demand"
        ),

        "historical_adr_30d": (
            historical_adr_30d,
            "Historical 30-day ADR"
        ),

        "historical_retention_rate": (
            historical_retention_rate,
            "Historical retention rate"
        )
    }

    validated_values = {}

    for feature, (value, label) in numeric_inputs.items():

        if isinstance(value, (bool, np.bool_)):

            raise ValueError(
                f"{label} must be a numeric value."
            )

        if not isinstance(
            value,
            (int, float, np.integer, np.floating)
        ):

            raise ValueError(
                f"{label} must be a numeric value."
            )

        try:

            numeric_value = float(value)

        except (ValueError, TypeError, OverflowError) as error:

            raise ValueError(
                f"{label} is outside the supported numeric range."
            ) from error

        if not np.isfinite(numeric_value):

            raise ValueError(
                f"{label} must be a finite numeric value."
            )

        validated_values[feature] = numeric_value

    # Provide clear business-facing validation messages.

    bookings = validated_values["rooms_on_books"]

    if bookings < 0 or not bookings.is_integer():

        raise ValueError(
            "Existing reservations must be a "
            "non-negative whole number."
        )

    for feature, label in [

        (
            "historical_demand_7d",
            "Historical 7-day demand"
        ),

        (
            "historical_demand_30d",
            "Historical 30-day demand"
        )
    ]:

        if validated_values[feature] < 0:

            raise ValueError(
                f"{label} cannot be negative."
            )

    if validated_values["historical_adr_30d"] <= 0:

        raise ValueError(
            "Historical 30-day ADR must be greater than zero."
        )

    retention = validated_values[
        "historical_retention_rate"
    ]

    if not 0 <= retention <= 1:

        raise ValueError(
            "Historical retention rate must be between "
            "0 and 1 (equivalent to 0%–100%)."
        )

    # Derive calendar features automatically.

    pricing_input = pd.DataFrame([{

        "stay_date": selected_date,

        "decision_date": decision_date,

        "day_of_week": selected_date.dayofweek,

        "month": selected_date.month,

        "is_weekend": int(
            selected_date.dayofweek >= 5
        ),

        "day_of_year": selected_date.dayofyear,

        **validated_values
    }])

    return validate_pricing_population(

        pricing_input,

        population_name="User pricing input",

        expected_observations=1
    )


def validate_pricing_assumptions(assumptions):
    """
    Validate configurable pricing assumptions.

    Reject invalid financial parameters before
    pricing simulation or optimization.
    """

    if not isinstance(
        assumptions,
        PricingAssumptions
    ):

        raise TypeError(
            "Provide a valid PricingAssumptions configuration."
        )

    capacity = assumptions.hotel_capacity

    if (
        isinstance(capacity, (bool, np.bool_))
        or not isinstance(capacity, Integral)
        or capacity <= 0
    ):

        raise ValueError(
            "Hotel capacity must be a positive whole number."
        )

    numeric_fields = {

        "price_elasticity":
            "Price elasticity",

        "minimum_price_multiplier":
            "Minimum price multiplier",

        "maximum_price_multiplier":
            "Maximum price multiplier",

        "price_increment":
            "Price increment"
    }

    values = {}

    for field, label in numeric_fields.items():

        value = getattr(assumptions, field)

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Real)
        ):

            raise ValueError(
                f"{label} must be numeric."
            )

        try:

            numeric_value = float(value)

        except (ValueError, TypeError, OverflowError) as error:

            raise ValueError(
                f"{label} is outside the supported numeric range."
            ) from error

        if not np.isfinite(numeric_value):

            raise ValueError(
                f"{label} must be finite."
            )

        values[field] = numeric_value

    if values["price_elasticity"] > 0:

        raise ValueError(
            "Price elasticity must be zero or negative "
            "under the approved demand response framework."
        )

    minimum = values["minimum_price_multiplier"]

    maximum = values["maximum_price_multiplier"]

    if minimum <= 0:

        raise ValueError(
            "Minimum price multiplier must be greater than zero."
        )

    if maximum <= 0:

        raise ValueError(
            "Maximum price multiplier must be greater than zero."
        )

    if minimum > maximum:

        raise ValueError(
            "Minimum candidate price cannot exceed "
            "maximum candidate price."
        )

    if not minimum <= 1.0 <= maximum:

        raise ValueError(
            "The candidate price range must include "
            "the reference price."
        )

    if values["price_increment"] <= 0:

        raise ValueError(
            "Price increment must be greater than zero."
        )

    return PricingAssumptions(

        hotel_capacity=int(capacity),

        **values
    )


def validate_price_search_space(
    reference_price,
    assumptions
):
    """
    Validate the reference price and candidate search space.

    Prevent invalid price boundaries, numerical overflow
    and excessively large candidate price grids.

    This function does not perform price optimization.
    """

    assumptions = validate_pricing_assumptions(
        assumptions
    )

    if (
        isinstance(reference_price, (bool, np.bool_))
        or not isinstance(reference_price, Real)
    ):

        raise ValueError(
            "Reference price must be numeric."
        )

    try:

        reference_price = float(reference_price)

    except (ValueError, TypeError, OverflowError) as error:

        raise ValueError(
            "Reference price is outside the supported range."
        ) from error

    if not np.isfinite(reference_price):

        raise ValueError(
            "Reference price must be finite."
        )

    if reference_price <= 0:

        raise ValueError(
            "Reference price must be greater than zero."
        )

    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore",
        divide="ignore"
    ):

        minimum_price = float(

            np.multiply(

                reference_price,

                assumptions.minimum_price_multiplier
            )
        )

        maximum_price = float(

            np.multiply(

                reference_price,

                assumptions.maximum_price_multiplier
            )
        )

    if not all(

        np.isfinite(value)

        for value in [
            minimum_price,
            maximum_price
        ]
    ):

        raise ValueError(
            "Calculated price boundaries must be finite. "
            "Reduce the reference price or price multipliers."
        )

    if minimum_price <= 0:

        raise ValueError(
            "Calculated minimum price must be greater "
            "than zero."
        )

    if not (
        minimum_price
        <= reference_price
        <= maximum_price
    ):

        raise ValueError(
            "The calculated price range must include "
            "the reference price."
        )

    price_range = maximum_price - minimum_price

    if price_range == 0:

        estimated_candidate_upper_bound = 1

    else:

        with np.errstate(
            over="ignore",
            divide="ignore",
            invalid="ignore"
        ):

            grid_ratio = float(

                np.divide(

                    price_range,

                    assumptions.price_increment
                )
            )

        if (
            not np.isfinite(grid_ratio)
            or grid_ratio > MAX_CANDIDATE_PRICES
        ):

            raise ValueError(
                "Candidate price grid is too large. "
                "Increase the price increment or narrow "
                "the permitted price range."
            )

        # Conservative upper bound allowing for
        # the reference price and both boundaries.

        estimated_candidate_upper_bound = (
            int(np.floor(grid_ratio)) + 3
        )

        if (
            estimated_candidate_upper_bound
            > MAX_CANDIDATE_PRICES
        ):

            raise ValueError(
                "Candidate price grid is too large. "
                "Increase the price increment or narrow "
                "the permitted price range."
            )

        # Ensure that the increment is representable
        # at the scale of the proposed selling prices.

        if (
            assumptions.price_increment < price_range

            and minimum_price
            + assumptions.price_increment
            <= minimum_price
        ):

            raise ValueError(
                "Price increment is too small for the "
                "numerical precision of this price range."
            )

    return {

        "reference_price": reference_price,

        "minimum_price": minimum_price,

        "maximum_price": maximum_price,

        "price_increment":
            assumptions.price_increment,

        "candidate_count_upper_bound":
            estimated_candidate_upper_bound
    }


def generate_pricing_baseline(
    predictor_frame,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):
    """
    Generate decision-time baseline pricing inputs.

    Returns:
        Raw and nonnegative demand forecasts.
        Lower, baseline and upper demand scenarios.
        Historical ADR reference price.
        Validated candidate price boundaries.
        Historical support warnings.

    Does not apply capacity constraints, price elasticity,
    revenue optimization or model retraining.
    """

    assumptions = validate_pricing_assumptions(
        assumptions
    )

    validated = (
        forecasting_policies.validate_predictor_frame(
            predictor_frame
        )
    )

    # Validate financial inputs before model inference.

    price_search_spaces = [

        validate_price_search_space(
            reference_price,
            assumptions
        )

        for reference_price in
        validated["historical_adr_30d"].to_numpy()
    ]

    forecast_result = generate_demand_forecast(
        validated
    )

    baseline_rows = []

    for position in range(len(validated)):

        single_input = validated.iloc[
            [position]
        ].copy()

        baseline_demand = float(
            forecast_result["predictions"][position]
        )

        raw_prediction = float(
            forecast_result["raw_predictions"][position]
        )

        demand_scenarios = (
            forecasting_policies.construct_demand_scenarios(

                baseline_demand,

                LOWER_DEMAND_ADJUSTMENT,

                UPPER_DEMAND_ADJUSTMENT
            )
        )

        # Preserve row-level support warnings rather than
        # assigning aggregate batch warnings to every date.

        support_report = (
            forecasting_policies.assess_predictor_support(

                single_input,

                training_range_lookup
            )
        )

        warning_features = support_report.loc[

            support_report["Review Required"],

            "Feature"

        ].tolist()

        search_space = price_search_spaces[position]

        baseline_rows.append({

            "raw_demand_prediction":
                raw_prediction,

            "lower_demand":
                float(demand_scenarios["lower_demand"]),

            "baseline_demand":
                float(demand_scenarios["baseline_demand"]),

            "upper_demand":
                float(demand_scenarios["upper_demand"]),

            "reference_price":
                search_space["reference_price"],

            "minimum_candidate_price":
                search_space["minimum_price"],

            "maximum_candidate_price":
                search_space["maximum_price"],

            "candidate_count_upper_bound":
                search_space["candidate_count_upper_bound"],

            "negative_prediction_clipped":
                raw_prediction < 0,

            "historical_support_review_required":
                bool(warning_features),

            "historical_support_warning_features":
                ", ".join(warning_features),

            "human_pricing_review_required":
                True
        })

    return pd.DataFrame(

        baseline_rows,

        index=validated.index
    )


def generate_baseline_population(
    population,
    population_name,
    expected_observations,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):
    """
    Combine approved decision-time inputs with
    baseline pricing quantities.
    """

    validated_population = validate_pricing_population(

        population.copy(deep=True),

        population_name,

        expected_observations
    ).reset_index(drop=True)

    baseline_results = generate_pricing_baseline(

        validated_population[
            CANDIDATE_FEATURES
        ].copy(),

        assumptions
    )

    result = pd.concat(

        [
            validated_population,
            baseline_results
        ],

        axis=1
    )

    result.insert(

        0,

        "pricing_population",

        population_name
    )

    return result


def interpret_pricing_baseline(baseline_row):
    """
    Produce structured business interpretation for
    a validated baseline pricing observation.

    The returned text is intended for the notebook
    and final application.

    No automatic pricing recommendation is made here.
    """

    baseline = float(
        baseline_row["baseline_demand"]
    )

    lower = float(
        baseline_row["lower_demand"]
    )

    upper = float(
        baseline_row["upper_demand"]
    )

    reference_price = float(
        baseline_row["reference_price"]
    )

    review_required = bool(

        baseline_row[
            "historical_support_review_required"
        ]
    )

    warning_features = baseline_row[
        "historical_support_warning_features"
    ]

    messages = {

        "demand_interpretation":

            f"The model forecasts {baseline:.1f} "
            "additional occupied rooms for the selected "
            "stay date.",

        "uncertainty_interpretation":

            f"The lower and upper demand scenarios "
            f"are {lower:.1f} and {upper:.1f} rooms. "
            f"Historical held-out coverage was "
            f"{EMPIRICAL_TEST_COVERAGE:.2f}%. "
            "Future coverage is not guaranteed.",

        "reference_price_interpretation":

            f"The reference price is "
            f"{reference_price:.2f} source currency "
            "units per room-night, based on historical "
            "30-day ADR rather than an observed "
            "current selling price.",

        "capacity_interpretation":

            "The demand forecast has not yet been "
            "constrained by sellable room capacity.",

        "human_review_interpretation":

            "A revenue manager must review the "
            "business assumptions and pricing results "
            "before implementing any price change."
    }

    if review_required:

        messages["support_status"] = (
            "Historical support review required"
        )

        messages["support_interpretation"] = (

            "The following inputs are outside the "
            f"historical training ranges: "
            f"{warning_features}. "
            "Forecast reliability may be reduced. "
            "Review the inputs and business context "
            "before using pricing results."
        )

    else:

        messages["support_status"] = (
            "No historical range warning"
        )

        messages["support_interpretation"] = (

            "All individual predictors are within "
            "their observed historical ranges. "
            "This does not guarantee forecast accuracy "
            "or support for every combination of inputs."
        )

    return messages


def calculate_inventory_position(
    rooms_on_books,
    historical_retention_rate,
    lower_demand,
    baseline_demand,
    upper_demand,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):
    """
    Calculate expected reservation retention,
    available inventory and capacity-constrained
    additional sales at the reference price.

    No price elasticity or revenue optimization
    is applied.

    Expected capacity conflicts remain visible
    and block new-sales pricing recommendations.
    """

    assumptions = validate_pricing_assumptions(
        assumptions
    )

    def validate_inventory_number(value, label):

        if (

            isinstance(value, (bool, np.bool_))

            or not isinstance(value, Real)
        ):

            raise ValueError(
                f"{label} must be numeric."
            )

        try:

            value = float(value)

        except (
            ValueError,
            TypeError,
            OverflowError
        ) as error:

            raise ValueError(
                f"{label} is outside the supported "
                "numeric range."
            ) from error

        if not np.isfinite(value):

            raise ValueError(
                f"{label} must be finite."
            )

        return value

    # Validate all incoming inventory quantities.

    rooms_on_books = validate_inventory_number(

        rooms_on_books,

        "Rooms on books"
    )

    retention_rate = validate_inventory_number(

        historical_retention_rate,

        "Historical retention rate"
    )

    lower_demand = validate_inventory_number(

        lower_demand,

        "Lower demand"
    )

    baseline_demand = validate_inventory_number(

        baseline_demand,

        "Baseline demand"
    )

    upper_demand = validate_inventory_number(

        upper_demand,

        "Upper demand"
    )

    capacity = validate_inventory_number(

        assumptions.hotel_capacity,

        "Hotel capacity"
    )

    if capacity <= 0:

        raise ValueError(
            "Hotel capacity must be greater than zero."
        )

    if (
        rooms_on_books < 0
        or not rooms_on_books.is_integer()
    ):

        raise ValueError(
            "Rooms on books must be a nonnegative "
            "whole number."
        )

    if not 0 <= retention_rate <= 1:

        raise ValueError(
            "Historical retention rate must be "
            "between 0 and 1 inclusive."
        )

    if min(
        lower_demand,
        baseline_demand,
        upper_demand
    ) < 0:

        raise ValueError(
            "Demand scenarios must be nonnegative."
        )

    if not (
        lower_demand
        <= baseline_demand
        <= upper_demand
    ):

        raise ValueError(
            "Demand scenarios must satisfy "
            "lower <= baseline <= upper."
        )

    # --------------------------------------------------------
    # Expected existing reservation retention
    # --------------------------------------------------------

    expected_retained = (

        rooms_on_books * retention_rate
    )

    expected_non_retained = (

        rooms_on_books - expected_retained
    )

    available_inventory = max(

        capacity - expected_retained,

        0.0
    )

    # --------------------------------------------------------
    # Booking exposure and capacity conflict
    # --------------------------------------------------------

    booking_exposure_rooms = max(

        rooms_on_books - capacity,

        0.0
    )

    expected_capacity_excess = max(

        expected_retained - capacity,

        0.0
    )

    booking_exposure_warning = (

        booking_exposure_rooms > 0
    )

    expected_capacity_conflict = (

        expected_capacity_excess > 0
    )

    no_available_inventory = (

        available_inventory == 0
    )

    # --------------------------------------------------------
    # Capacity-constrained demand at reference price
    # --------------------------------------------------------

    lower_rooms_sold = min(

        lower_demand,

        available_inventory
    )

    baseline_rooms_sold = min(

        baseline_demand,

        available_inventory
    )

    upper_rooms_sold = min(

        upper_demand,

        available_inventory
    )

    lower_unserved_demand = max(

        lower_demand - lower_rooms_sold,

        0.0
    )

    baseline_unserved_demand = max(

        baseline_demand - baseline_rooms_sold,

        0.0
    )

    upper_unserved_demand = max(

        upper_demand - upper_rooms_sold,

        0.0
    )

    # --------------------------------------------------------
    # Expected total occupancy at reference price
    # --------------------------------------------------------

    expected_total_occupancy = (

        expected_retained + baseline_rooms_sold
    )

    with np.errstate(

        over="ignore",

        divide="ignore",

        invalid="ignore"
    ):

        existing_utilization_pct = float(

            np.divide(expected_retained, capacity)
            * 100
        )

        baseline_total_utilization_pct = float(

            np.divide(
                expected_total_occupancy,
                capacity
            ) * 100
        )

    # --------------------------------------------------------
    # Determine operational status
    # --------------------------------------------------------

    if expected_capacity_conflict:

        inventory_status = (
            "Expected capacity conflict"
        )

        inventory_message = (

            f"Expected retained reservations exceed "
            f"assumed capacity by "
            f"{expected_capacity_excess:.2f} rooms. "
            "Resolve the capacity conflict before "
            "recommending prices for additional sales."
        )

    elif no_available_inventory:

        inventory_status = (
            "No expected available inventory"
        )

        inventory_message = (

            "Expected retained reservations consume "
            "all assumed sellable capacity. "
            "No additional sales are currently modeled."
        )

    elif booking_exposure_warning:

        inventory_status = (
            "Booking exposure review required"
        )

        inventory_message = (

            f"Rooms on books exceed assumed capacity "
            f"by {booking_exposure_rooms:.2f} rooms. "
            "Expected cancellations or other "
            "non-retention may release inventory, "
            "but availability is not guaranteed."
        )

    elif baseline_unserved_demand > 0:

        inventory_status = (
            "Baseline demand exceeds inventory"
        )

        inventory_message = (

            f"Baseline additional demand exceeds "
            f"expected available inventory by "
            f"{baseline_unserved_demand:.2f} rooms."
        )

    else:

        inventory_status = (
            "Expected inventory available"
        )

        inventory_message = (

            f"Approximately "
            f"{available_inventory:.2f} rooms "
            "are expected to remain available "
            "under the selected assumptions."
        )

    # --------------------------------------------------------
    # Construct structured output
    # --------------------------------------------------------

    result = {

        "assumed_hotel_capacity":
            assumptions.hotel_capacity,

        "expected_retained_reservations":
            expected_retained,

        "expected_non_retained_reservations":
            expected_non_retained,

        "available_inventory":
            available_inventory,

        "existing_capacity_utilization_pct":
            existing_utilization_pct,

        "booking_exposure_rooms":
            booking_exposure_rooms,

        "booking_exposure_warning":
            booking_exposure_warning,

        "expected_capacity_excess":
            expected_capacity_excess,

        "expected_capacity_conflict":
            expected_capacity_conflict,

        "no_available_inventory":
            no_available_inventory,

        "lower_rooms_sold_at_reference":
            lower_rooms_sold,

        "baseline_rooms_sold_at_reference":
            baseline_rooms_sold,

        "upper_rooms_sold_at_reference":
            upper_rooms_sold,

        "lower_unserved_demand_at_reference":
            lower_unserved_demand,

        "baseline_unserved_demand_at_reference":
            baseline_unserved_demand,

        "upper_unserved_demand_at_reference":
            upper_unserved_demand,

        "baseline_expected_total_occupancy":
            expected_total_occupancy,

        "baseline_total_utilization_pct":
            baseline_total_utilization_pct,

        "remaining_inventory_at_reference":

            max(
                available_inventory
                - baseline_rooms_sold,
                0.0
            ),

        "baseline_inventory_constrained":

            baseline_unserved_demand > 0,

        "pricing_recommendation_eligible":

            not expected_capacity_conflict

            and not no_available_inventory,

        "inventory_status":
            inventory_status,

        "inventory_message":
            inventory_message
    }

    # Reject numerical overflow before downstream use.

    numeric_outputs = [

        value

        for value in result.values()

        if isinstance(value, Real)

        and not isinstance(value, (bool, np.bool_))
    ]

    if not np.isfinite(

        np.asarray(numeric_outputs, dtype=float)

    ).all():

        raise ValueError(

            "Inventory calculations exceed the "
            "supported numerical range. "
            "Review capacity and reservation inputs."
        )

    return result


def generate_inventory_population(
    baseline_population,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):
    """
    Append expected inventory calculations to a
    validated baseline pricing population.

    Preserve all original baseline quantities and
    historical support warnings.
    """

    assumptions = validate_pricing_assumptions(
        assumptions
    )

    if not isinstance(
        baseline_population,
        pd.DataFrame
    ):

        raise ValueError(
            "Baseline pricing population must "
            "be a pandas DataFrame."
        )

    if baseline_population.empty:

        raise ValueError(
            "At least one baseline pricing "
            "observation is required."
        )

    if not baseline_population.columns.is_unique:

        raise ValueError(
            "Baseline pricing columns must be unique."
        )

    missing_columns = [

        column

        for column in INVENTORY_INPUT_COLUMNS

        if column not in baseline_population.columns
    ]

    if missing_columns:

        raise ValueError(

            "Missing required inventory inputs: "

            + ", ".join(missing_columns)
        )

    if TARGET_COLUMN in baseline_population.columns:

        raise ValueError(

            "Realized demand outcomes are not "
            "permitted in inventory calculations."
        )

    inventory_rows = []

    for values in baseline_population[
        INVENTORY_INPUT_COLUMNS
    ].itertuples(index=False, name=None):

        inventory_rows.append(

            calculate_inventory_position(

                *values,

                assumptions=assumptions
            )
        )

    inventory_results = pd.DataFrame(

        inventory_rows,

        index=baseline_population.index
    )

    overlapping_columns = (

        set(inventory_results.columns)

        & set(baseline_population.columns)
    )

    if overlapping_columns:

        raise ValueError(

            "Inventory output columns already exist: "

            + ", ".join(sorted(overlapping_columns))
        )

    return pd.concat(

        [

            baseline_population.copy(deep=True),

            inventory_results
        ],

        axis=1
    )


def interpret_inventory_position(inventory_row):
    """
    Produce user-facing operational guidance.

    This interpretation does not authorize pricing
    execution or confirm physical room availability.
    """

    capacity = float(
        inventory_row["assumed_hotel_capacity"]
    )

    retained = float(
        inventory_row["expected_retained_reservations"]
    )

    available = float(
        inventory_row["available_inventory"]
    )

    baseline_sales = float(
        inventory_row["baseline_rooms_sold_at_reference"]
    )

    unserved = float(
        inventory_row[
            "baseline_unserved_demand_at_reference"
        ]
    )

    messages = {

        "inventory_status":
            inventory_row["inventory_status"],

        "retention_interpretation":

            f"Approximately {retained:.2f} existing "
            "reservations are expected to be retained.",

        "availability_interpretation":

            f"Under the assumed {capacity:.0f}-room "
            f"capacity, expected available inventory "
            f"is {available:.2f} rooms.",

        "sales_interpretation":

            f"At the reference price, expected "
            f"additional sales are {baseline_sales:.2f} "
            f"rooms, with {unserved:.2f} forecast "
            "room demand not served by expected inventory.",

        "operational_message":
            inventory_row["inventory_message"],

        "capacity_limitation":

            "Capacity and reservation retention are "
            "assumptions. Expected availability is "
            "not guaranteed physical availability."
    }

    if inventory_row["expected_capacity_conflict"]:

        messages["recommended_action"] = (

            "Resolve the expected capacity conflict "
            "before recommending prices for new sales."
        )

    elif inventory_row["no_available_inventory"]:

        messages["recommended_action"] = (

            "Do not recommend a new-sales price "
            "while expected inventory is unavailable."
        )

    elif inventory_row["booking_exposure_warning"]:

        messages["recommended_action"] = (

            "Review existing booking exposure and "
            "verify sellable inventory before using "
            "any simulated pricing recommendation."
        )

    elif inventory_row["baseline_inventory_constrained"]:

        messages["recommended_action"] = (

            "Evaluate price-response scenarios while "
            "respecting expected inventory constraints."
        )

    else:

        messages["recommended_action"] = (

            "Proceed to conditional price simulation. "
            "Human pricing review remains required."
        )

    return messages


def validate_price_response_number(
    value,
    label
):
    """Validate a finite, real numerical input."""

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
    ):
        raise ValueError(
            f"{label} must be numeric."
        )

    try:
        value = float(value)

    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(
            f"{label} is outside the supported numeric range."
        ) from error

    if not np.isfinite(value):
        raise ValueError(
            f"{label} must be finite."
        )

    return value


def calculate_price_adjusted_demand(
    baseline_demand,
    reference_price,
    candidate_price,
    price_elasticity
):
    """
    Calculate conditional additional demand using
    a constant-elasticity response function.

    This is an assumption-based simulation,
    not a causal demand estimate.

    Capacity constraints are applied separately.
    """

    baseline_demand = validate_price_response_number(
        baseline_demand,
        "Baseline demand"
    )

    reference_price = validate_price_response_number(
        reference_price,
        "Reference price"
    )

    candidate_price = validate_price_response_number(
        candidate_price,
        "Candidate price"
    )

    price_elasticity = validate_price_response_number(
        price_elasticity,
        "Price elasticity"
    )

    if baseline_demand < 0:
        raise ValueError(
            "Baseline demand must be nonnegative."
        )

    if reference_price <= 0:
        raise ValueError(
            "Reference price must be greater than zero."
        )

    if candidate_price <= 0:
        raise ValueError(
            "Candidate price must be greater than zero."
        )

    if price_elasticity > 0:
        raise ValueError(
            "Price elasticity must be zero or negative."
        )

    # Exact identity cases avoid unnecessary
    # floating-point calculations.

    if baseline_demand == 0:
        return 0.0

    if (
        candidate_price == reference_price
        or price_elasticity == 0
    ):
        return baseline_demand

    # Log-space calculation improves numerical safety
    # compared with directly exponentiating price ratios.

    with np.errstate(
        over="ignore",
        under="ignore",
        divide="ignore",
        invalid="ignore"
    ):

        log_price_ratio = (
            np.log(candidate_price)
            - np.log(reference_price)
        )

        log_adjusted_demand = (
            np.log(baseline_demand)
            + price_elasticity * log_price_ratio
        )

        adjusted_demand = float(
            np.exp(log_adjusted_demand)
        )

    if not np.isfinite(adjusted_demand):
        raise ValueError(
            "Price-adjusted demand exceeds the supported "
            "numerical range. Review the price and "
            "elasticity assumptions."
        )

    if adjusted_demand == 0:
        raise ValueError(
            "Price-adjusted demand is below the supported "
            "numerical range. Review the price and "
            "elasticity assumptions."
        )

    return adjusted_demand


def generate_candidate_prices(
    reference_price,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):
    """
    Generate a sorted, unique candidate-price grid.

    The reference price and both boundaries are
    always included.

    Grid spacing is anchored at the minimum price.
    Reference and boundary prices may be off-grid.
    """

    assumptions = validate_pricing_assumptions(
        assumptions
    )

    search_space = validate_price_search_space(
        reference_price,
        assumptions
    )

    reference = float(
        search_space["reference_price"]
    )

    minimum = float(
        search_space["minimum_price"]
    )

    maximum = float(
        search_space["maximum_price"]
    )

    increment = float(
        search_space["price_increment"]
    )

    if minimum == maximum:
        return np.array(
            [reference],
            dtype=float
        )

    price_range = maximum - minimum

    number_of_steps = int(
        np.floor(price_range / increment)
    )

    if number_of_steps + 3 > MAX_CANDIDATE_PRICES:
        raise ValueError(
            "Candidate price grid exceeds the "
            "maximum permitted size."
        )

    with np.errstate(
        over="ignore",
        invalid="ignore"
    ):

        regular_grid = (
            minimum
            + np.arange(
                number_of_steps + 1,
                dtype=float
            ) * increment
        )

    if not np.isfinite(regular_grid).all():
        raise ValueError(
            "Candidate price grid contains "
            "nonfinite numerical values."
        )

    if (
        len(regular_grid) > 1
        and not np.all(np.diff(regular_grid) > 0)
    ):
        raise ValueError(
            "Price increment is too small for "
            "the selected numerical price range."
        )

    # Remove numerical overshoots before adding
    # exact reference and boundary prices.

    regular_grid = regular_grid[
        (regular_grid >= minimum)
        & (regular_grid <= maximum)
    ]

    # Remove floating-point near-duplicates around
    # mandatory prices without rounding the boundaries.

    mandatory_prices = np.unique(
        np.array(
            [minimum, reference, maximum],
            dtype=float
        )
    )

    for mandatory_price in mandatory_prices:

        tolerance = min(
            increment * 1e-8,
            abs(np.spacing(mandatory_price)) * 4
        )

        regular_grid = regular_grid[
            np.abs(
                regular_grid - mandatory_price
            ) > tolerance
        ]

    candidate_prices = np.unique(
        np.concatenate([
            regular_grid,
            mandatory_prices
        ])
    )

    if (
        len(candidate_prices) == 0
        or len(candidate_prices) > MAX_CANDIDATE_PRICES
        or not np.isfinite(candidate_prices).all()
        or not np.all(candidate_prices > 0)
        or not np.all(candidate_prices >= minimum)
        or not np.all(candidate_prices <= maximum)
        or reference not in candidate_prices
        or minimum not in candidate_prices
        or maximum not in candidate_prices
    ):
        raise ValueError(
            "Candidate price grid failed business "
            "or numerical validation."
        )

    return candidate_prices


def generate_price_response(
    reference_price,
    lower_demand,
    baseline_demand,
    upper_demand,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):
    """
    Generate lower, baseline and upper demand
    scenarios across all permitted candidate prices.

    No inventory constraints or revenue calculations
    are applied in this function.
    """

    assumptions = validate_pricing_assumptions(
        assumptions
    )

    demand_values = [

        validate_price_response_number(
            lower_demand,
            "Lower demand"
        ),

        validate_price_response_number(
            baseline_demand,
            "Baseline demand"
        ),

        validate_price_response_number(
            upper_demand,
            "Upper demand"
        )
    ]

    if min(demand_values) < 0:
        raise ValueError(
            "Demand scenarios must be nonnegative."
        )

    if not (
        demand_values[0]
        <= demand_values[1]
        <= demand_values[2]
    ):
        raise ValueError(
            "Demand scenarios must satisfy "
            "lower <= baseline <= upper."
        )

    reference_price = validate_price_response_number(
        reference_price,
        "Reference price"
    )

    candidate_prices = generate_candidate_prices(
        reference_price,
        assumptions
    )

    response = pd.DataFrame({

        "candidate_price":
            candidate_prices,

        "reference_price":
            reference_price,

        "assumed_price_elasticity":
            assumptions.price_elasticity,

        "price_change_pct":

            100 * (
                candidate_prices / reference_price - 1
            ),

        "is_reference_price":
            candidate_prices == reference_price
    })

    for scenario, demand in zip(
        PRICE_RESPONSE_SCENARIOS,
        demand_values
    ):

        response[
            f"{scenario}_price_adjusted_demand"
        ] = [

            calculate_price_adjusted_demand(
                demand,
                reference_price,
                candidate_price,
                assumptions.price_elasticity
            )

            for candidate_price in candidate_prices
        ]

    response["baseline_demand_change_rooms"] = (

        response["baseline_price_adjusted_demand"]
        - demand_values[1]
    )

    # Percentage change is undefined when the
    # original baseline demand is zero.

    if demand_values[1] > 0:

        response["baseline_demand_change_pct"] = (

            100 * (
                response["baseline_price_adjusted_demand"]
                / demand_values[1]
                - 1
            )
        )

    else:

        response["baseline_demand_change_pct"] = np.nan

    response["baseline_demand_change_pct_defined"] = (
        demand_values[1] > 0
    )

    # Verify the core numerical outputs.
    # Undefined percentage changes are deliberately
    # excluded from this finite-value requirement.

    required_numeric_columns = [

        "candidate_price",
        "reference_price",
        "assumed_price_elasticity",
        "price_change_pct",
        "lower_price_adjusted_demand",
        "baseline_price_adjusted_demand",
        "upper_price_adjusted_demand",
        "baseline_demand_change_rooms"
    ]

    if not np.isfinite(
        response[
            required_numeric_columns
        ].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Price-response results contain "
            "unsupported numerical values."
        )

    if demand_values[1] > 0:

        if not np.isfinite(
            response["baseline_demand_change_pct"]
        ).all():

            raise ValueError(
                "Demand percentage change exceeds "
                "the supported numerical range."
            )

    return response


def generate_price_response_population(
    inventory_population,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):
    """
    Generate conditional demand responses for
    a validated inventory population.

    Existing inventory and review flags are preserved.
    """

    assumptions = validate_pricing_assumptions(
        assumptions
    )

    if not isinstance(
        inventory_population,
        pd.DataFrame
    ):
        raise ValueError(
            "Inventory population must be a DataFrame."
        )

    if inventory_population.empty:
        raise ValueError(
            "At least one inventory observation is required."
        )

    if not inventory_population.columns.is_unique:
        raise ValueError(
            "Inventory population columns must be unique."
        )

    missing_columns = [

        column

        for column in PRICE_RESPONSE_REQUIRED_COLUMNS

        if column not in inventory_population.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required price-response inputs: "
            + ", ".join(missing_columns)
        )

    if TARGET_COLUMN in inventory_population.columns:
        raise ValueError(
            "Realized demand outcomes are not permitted "
            "in price-response calculations."
        )

    if inventory_population["stay_date"].duplicated().any():
        raise ValueError(
            "Inventory population must contain "
            "unique stay dates."
        )

    if not inventory_population[
        "assumed_hotel_capacity"
    ].eq(assumptions.hotel_capacity).all():

        raise ValueError(
            "Inventory capacity does not match the "
            "selected business assumptions. "
            "Recalculate inventory before simulation."
        )

    response_frames = []

    for _, row in inventory_population.iterrows():

        response = generate_price_response(

            reference_price=row["reference_price"],

            lower_demand=row["lower_demand"],

            baseline_demand=row["baseline_demand"],

            upper_demand=row["upper_demand"],

            assumptions=assumptions
        )

        overlapping_columns = (

            set(response.columns)
            & set(inventory_population.columns)

        ) - {"reference_price"}

        if overlapping_columns:

            raise ValueError(
                "Price-response output columns already exist: "
                + ", ".join(sorted(overlapping_columns))
            )

        # Preserve all validated upstream information.
        # This includes historical support warnings,
        # inventory status and human review requirements.

        for column in inventory_population.columns:

            if column not in response.columns:

                response[column] = row[column]

        response_frames.append(response)

    return pd.concat(
        response_frames,
        ignore_index=True
    )


def calculate_capacity_constrained_revenue(
    candidate_price,
    adjusted_demand,
    available_inventory
):
    """
    Calculate expected additional sales and incremental
    room revenue under expected inventory constraints.

    All monetary values use source currency units.
    """

    price = validate_price_response_number(
        candidate_price, "Candidate price"
    )

    demand = validate_price_response_number(
        adjusted_demand, "Adjusted demand"
    )

    inventory = validate_price_response_number(
        available_inventory, "Available inventory"
    )

    if price <= 0:
        raise ValueError(
            "Candidate price must be greater than zero."
        )

    if demand < 0:
        raise ValueError(
            "Adjusted demand must be nonnegative."
        )

    if inventory < 0:
        raise ValueError(
            "Available inventory must be nonnegative."
        )

    sales = min(demand, inventory)
    unserved = demand - sales
    remaining = inventory - sales

    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore"
    ):
        revenue = float(
            np.multiply(price, sales)
        )

    if not np.isfinite(revenue):
        raise ValueError(
            "Calculated revenue exceeds the supported "
            "numerical range."
        )

    if price > 0 and sales > 0 and revenue == 0:
        raise ValueError(
            "Calculated revenue is below the supported "
            "numerical range."
        )

    return {
        "expected_additional_sales": sales,
        "unserved_demand": unserved,
        "remaining_inventory": remaining,
        "incremental_revenue": revenue,

        # Distinct from Section 6 inventory outputs.
        "price_adjusted_inventory_constrained":
            demand > inventory
    }


def simulate_revenue_population(price_response):

    if not isinstance(price_response, pd.DataFrame):
        raise ValueError(
            "Price response must be a DataFrame."
        )

    if price_response.empty:
        raise ValueError(
            "At least one candidate price is required."
        )

    if not price_response.columns.is_unique:
        raise ValueError(
            "Price response columns must be unique."
        )

    missing = [
        column
        for column in REVENUE_REQUIRED_COLUMNS
        if column not in price_response.columns
    ]

    if missing:
        raise ValueError(
            "Missing revenue simulation inputs: "
            + ", ".join(missing)
        )

    if TARGET_COLUMN in price_response.columns:
        raise ValueError(
            "Realized demand outcomes are not permitted "
            "in revenue simulation."
        )

    if price_response["stay_date"].isna().any():
        raise ValueError(
            "Stay dates must not be missing."
        )

    if price_response["decision_date"].isna().any():
        raise ValueError(
            "Decision dates must not be missing."
        )

    if price_response.duplicated(
        ["stay_date", "candidate_price"]
    ).any():
        raise ValueError(
            "Candidate prices must be unique within dates."
        )

    result = price_response.copy(deep=True)

    # --------------------------------------------------------
    # Validate Boolean fields
    # --------------------------------------------------------

    boolean_columns = [
        "is_reference_price",
        "expected_capacity_conflict",
        "no_available_inventory",
        "pricing_recommendation_eligible",
        "historical_support_review_required",
        "human_pricing_review_required"
    ]

    for column in boolean_columns:

        if (
            not pd.api.types.is_bool_dtype(result[column])
            or result[column].isna().any()
        ):
            raise ValueError(
                f"{column} must contain valid Boolean values."
            )

    # --------------------------------------------------------
    # Validate numerical fields
    # --------------------------------------------------------

    numeric_columns = [
        "candidate_price",
        "reference_price",
        "available_inventory",
        "expected_retained_reservations",
        "assumed_hotel_capacity",
        "lower_price_adjusted_demand",
        "baseline_price_adjusted_demand",
        "upper_price_adjusted_demand"
    ]

    for column in numeric_columns:

        if (
            not pd.api.types.is_numeric_dtype(result[column])
            or pd.api.types.is_bool_dtype(result[column])
            or pd.api.types.is_complex_dtype(result[column])
        ):
            raise ValueError(
                f"{column} must contain real numeric values."
            )

        if result[column].isna().any():
            raise ValueError(
                f"{column} must not contain missing values."
            )

        if not np.isfinite(
            result[column].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"{column} must contain finite values."
            )

    if (
        result["candidate_price"].le(0).any()
        or result["reference_price"].le(0).any()
    ):
        raise ValueError(
            "Candidate and reference prices must be positive."
        )

    if result["assumed_hotel_capacity"].le(0).any():
        raise ValueError(
            "Hotel capacity must be positive."
        )

    capacity = result[
        "assumed_hotel_capacity"
    ].to_numpy(dtype=float)

    if not np.equal(
        capacity,
        np.floor(capacity)
    ).all():
        raise ValueError(
            "Hotel capacity must be a whole number."
        )

    if result[
        "expected_retained_reservations"
    ].lt(0).any():
        raise ValueError(
            "Expected retained reservations "
            "must be nonnegative."
        )

    # --------------------------------------------------------
    # Reconcile expected inventory
    # --------------------------------------------------------

    expected_inventory = np.maximum(
        result["assumed_hotel_capacity"]
        - result["expected_retained_reservations"],
        0
    )

    if not np.allclose(
        result["available_inventory"],
        expected_inventory,
        atol=NUMERIC_ATOL,
        rtol=NUMERIC_RTOL
    ):
        raise ValueError(
            "Available inventory does not reconcile "
            "with capacity and retained reservations."
        )

    if result["available_inventory"].lt(0).any():
        raise ValueError(
            "Available inventory must be nonnegative."
        )

    if (
        result["available_inventory"]
        > result["assumed_hotel_capacity"]
    ).any():
        raise ValueError(
            "Available inventory cannot exceed capacity."
        )

    expected_conflict = (
        result["expected_retained_reservations"]
        > result["assumed_hotel_capacity"]
    )

    if not result[
        "expected_capacity_conflict"
    ].eq(expected_conflict).all():
        raise ValueError(
            "Capacity conflict flags do not reconcile."
        )

    # A capacity conflict must never permit additional sales.

    if result.loc[
        expected_conflict,
        "available_inventory"
    ].ne(0).any():
        raise ValueError(
            "Capacity conflicts must have zero "
            "available inventory."
        )

    if not result["no_available_inventory"].eq(
        result["available_inventory"].eq(0)
    ).all():
        raise ValueError(
            "No-available-inventory flags do not reconcile."
        )

    if (
        result["pricing_recommendation_eligible"]
        & (
            result["expected_capacity_conflict"]
            | result["no_available_inventory"]
        )
    ).any():
        raise ValueError(
            "Pricing eligibility conflicts "
            "with inventory status."
        )

    if not result[
        "human_pricing_review_required"
    ].all():
        raise ValueError(
            "Human pricing review must remain mandatory."
        )

    # --------------------------------------------------------
    # Validate demand scenario ordering
    # --------------------------------------------------------

    demand_columns = [
        f"{scenario}_price_adjusted_demand"
        for scenario in REVENUE_SCENARIOS
    ]

    if result[demand_columns].lt(0).any().any():
        raise ValueError(
            "Adjusted demand must be nonnegative."
        )

    if (
        result["lower_price_adjusted_demand"]
        > result["baseline_price_adjusted_demand"]
    ).any() or (
        result["baseline_price_adjusted_demand"]
        > result["upper_price_adjusted_demand"]
    ).any():
        raise ValueError(
            "Demand scenarios must remain correctly ordered."
        )

    # --------------------------------------------------------
    # Validate reference price identity
    # --------------------------------------------------------

    expected_reference_flag = result[
        "candidate_price"
    ].eq(result["reference_price"])

    if not result["is_reference_price"].eq(
        expected_reference_flag
    ).all():
        raise ValueError(
            "Reference price flags do not reconcile."
        )

    reference_counts = result.groupby(
        "stay_date"
    )["is_reference_price"].sum()

    if not reference_counts.eq(1).all():
        raise ValueError(
            "Each stay date must have exactly one "
            "reference price candidate."
        )

    # --------------------------------------------------------
    # Validate date-level conditions
    # --------------------------------------------------------

    constant_columns = [
        "reference_price",
        "available_inventory",
        "assumed_hotel_capacity",
        "expected_retained_reservations",
        "expected_capacity_conflict",
        "no_available_inventory",
        "pricing_recommendation_eligible",
        "historical_support_review_required",
        "human_pricing_review_required",
        "pricing_population",
        "decision_date"
    ]

    if not result.groupby("stay_date")[
        constant_columns
    ].nunique(dropna=False).eq(1).all().all():
        raise ValueError(
            "Inventory or reference conditions vary "
            "within the same stay date."
        )

    # --------------------------------------------------------
    # Prevent accidental overwriting of upstream columns
    # --------------------------------------------------------
    # Section 6 already contains:
    # baseline_inventory_constrained
    # baseline_expected_total_occupancy
    #
    # Section 8 uses distinct price-adjusted names.

    output_columns = [
        f"{scenario}_{metric}"
        for scenario in REVENUE_SCENARIOS
        for metric in [
            "expected_additional_sales",
            "unserved_demand",
            "remaining_inventory",
            "incremental_revenue",
            "price_adjusted_inventory_constrained",
            "reference_revenue",
            "revenue_change",
            "revenue_change_pct",
            "revenue_change_pct_defined",
            "price_adjusted_total_occupancy"
        ]
    ]

    collisions = (
        set(output_columns)
        & set(result.columns)
    )

    if collisions:
        raise ValueError(
            "Revenue output columns already exist: "
            + ", ".join(sorted(collisions))
        )

    # --------------------------------------------------------
    # Calculate financial outcomes for all demand scenarios
    # --------------------------------------------------------

    for scenario in REVENUE_SCENARIOS:

        calculations = [

            calculate_capacity_constrained_revenue(
                price,
                demand,
                inventory
            )

            for price, demand, inventory in zip(

                result["candidate_price"],

                result[
                    f"{scenario}_price_adjusted_demand"
                ],

                result["available_inventory"]
            )
        ]

        calculation_frame = pd.DataFrame(
            calculations,
            index=result.index
        ).add_prefix(f"{scenario}_")

        result = pd.concat(
            [result, calculation_frame],
            axis=1
        )

        revenue_column = (
            f"{scenario}_incremental_revenue"
        )

        reference_column = (
            f"{scenario}_reference_revenue"
        )

        reference_lookup = result.loc[

            result["is_reference_price"],

            ["stay_date", revenue_column]

        ].set_index("stay_date")[revenue_column]

        result[reference_column] = result[
            "stay_date"
        ].map(reference_lookup)

        result[f"{scenario}_revenue_change"] = (

            result[revenue_column]

            - result[reference_column]
        )

        reference_positive = result[
            reference_column
        ].gt(0)

        result[
            f"{scenario}_revenue_change_pct_defined"
        ] = reference_positive

        percentage_change = np.full(
            len(result),
            np.nan,
            dtype=float
        )

        positive_mask = (
            reference_positive.to_numpy(dtype=bool)
        )

        with np.errstate(
            over="ignore",
            divide="ignore",
            invalid="ignore"
        ):

            percentage_change[positive_mask] = (

                result.loc[
                    reference_positive,
                    f"{scenario}_revenue_change"
                ].to_numpy(dtype=float)

                / result.loc[
                    reference_positive,
                    reference_column
                ].to_numpy(dtype=float)

            ) * 100

        if not np.isfinite(
            percentage_change[positive_mask]
        ).all():
            raise ValueError(
                "Revenue percentage change exceeds "
                "the supported numerical range."
            )

        result[
            f"{scenario}_revenue_change_pct"
        ] = percentage_change

        # Distinct from the original Section 6 occupancy.

        result[
            f"{scenario}_price_adjusted_total_occupancy"
        ] = (

            result["expected_retained_reservations"]

            + result[
                f"{scenario}_expected_additional_sales"
            ]
        )

    # --------------------------------------------------------
    # Final numerical safety validation
    # --------------------------------------------------------

    required_finite = [
        column
        for column in output_columns
        if not column.endswith("_pct")
    ]

    if not np.isfinite(
        result[required_finite].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Revenue simulation produced nonfinite outputs."
        )

    if not result.columns.is_unique:
        raise ValueError(
            "Revenue simulation produced duplicate columns."
        )

    return result


def validate_optimization_population(
    revenue_population,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):
    """
    Validate the complete financial candidate population.

    Reconstruct price response and financial calculations
    without performing forecasting inference or retraining.
    """

    assumptions = validate_pricing_assumptions(
        assumptions
    )

    if not isinstance(revenue_population, pd.DataFrame):
        raise ValueError(
            "Optimization input must be a pandas DataFrame."
        )

    if revenue_population.empty:
        raise ValueError(
            "Optimization requires at least one candidate price."
        )

    if not revenue_population.columns.is_unique:
        raise ValueError(
            "Optimization column names must be unique."
        )

    if TARGET_COLUMN in revenue_population.columns:
        raise ValueError(
            "Realized demand is not permitted in optimization."
        )

    missing = [
        column
        for column in OPTIMIZATION_REQUIRED_COLUMNS
        if column not in revenue_population.columns
    ]

    if missing:
        raise ValueError(
            "Missing optimization inputs: "
            + ", ".join(missing)
        )

    validated = revenue_population.copy(deep=True)

    # Reuse the existing financial validation layer.

    financial_inputs = validated[
        list(REVENUE_REQUIRED_COLUMNS)
    ].copy()

    reconstructed = simulate_revenue_population(
        financial_inputs
    )

    # Reconcile every generated financial output.

    financial_output_columns = [
        column
        for column in reconstructed.columns
        if column not in financial_inputs.columns
    ]

    for column in financial_output_columns:

        if column not in validated.columns:
            raise ValueError(
                f"Missing financial output: {column}."
            )

        expected = reconstructed[column]
        actual = validated[column]

        if pd.api.types.is_bool_dtype(expected):

            if (
                not pd.api.types.is_bool_dtype(actual)
                or actual.isna().any()
                or not np.array_equal(actual, expected)
            ):
                raise ValueError(
                    f"Financial Boolean output does not "
                    f"reconcile: {column}."
                )

        elif pd.api.types.is_numeric_dtype(expected):

            if (
                not pd.api.types.is_numeric_dtype(actual)
                or pd.api.types.is_bool_dtype(actual)
                or pd.api.types.is_complex_dtype(actual)
            ):
                raise ValueError(
                    f"Financial output must be numeric: {column}."
                )

            if not np.allclose(
                actual.to_numpy(dtype=float),
                expected.to_numpy(dtype=float),
                atol=NUMERIC_ATOL,
                rtol=NUMERIC_RTOL,
                equal_nan=True
            ):
                raise ValueError(
                    f"Financial output does not reconcile: "
                    f"{column}."
                )

        elif not actual.equals(expected):
            raise ValueError(
                f"Financial output does not reconcile: {column}."
            )

    # Validate calendar dates and forecast horizon.

    for column in ("stay_date", "decision_date"):

        try:
            validated[column] = pd.to_datetime(
                validated[column],
                errors="raise"
            )
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(
                f"{column} must contain valid calendar dates."
            ) from exc

        if validated[column].isna().any():
            raise ValueError(
                f"{column} contains missing dates."
            )

        if validated[column].dt.tz is not None:
            raise ValueError(
                f"{column} must not contain time zones."
            )

        if not validated[column].eq(
            validated[column].dt.normalize()
        ).all():
            raise ValueError(
                f"{column} must contain calendar dates only."
            )

    if not (
        validated["stay_date"]
        - validated["decision_date"]
    ).dt.days.eq(FORECAST_HORIZON_DAYS).all():

        raise ValueError(
            "Decision dates must match the forecast horizon."
        )

    # Validate capacity and elasticity assumptions.

    if not validated["assumed_hotel_capacity"].eq(
        assumptions.hotel_capacity
    ).all():

        raise ValueError(
            "Candidate capacity does not match "
            "the specified pricing assumptions."
        )

    if "assumed_price_elasticity" in validated.columns:

        elasticity = validated["assumed_price_elasticity"]

        if (
            not pd.api.types.is_numeric_dtype(elasticity)
            or pd.api.types.is_bool_dtype(elasticity)
            or not np.isfinite(
                elasticity.to_numpy(dtype=float)
            ).all()
            or not np.allclose(
                elasticity,
                assumptions.price_elasticity,
                atol=NUMERIC_ATOL,
                rtol=NUMERIC_RTOL
            )
        ):
            raise ValueError(
                "Candidate elasticity does not match "
                "the specified pricing assumptions."
            )

    return validated


def validate_date_candidate_group(
    date_candidates,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):

    if date_candidates["stay_date"].nunique() != 1:
        raise ValueError(
            "Date optimization requires exactly one stay date."
        )

    constant_columns = [
        "decision_date",
        "reference_price",
        "assumed_hotel_capacity",
        "expected_retained_reservations",
        "available_inventory",
        "expected_capacity_conflict",
        "no_available_inventory",
        "pricing_recommendation_eligible",
        "historical_support_review_required",
        "human_pricing_review_required"
    ]

    optional_constant_columns = [
        "historical_support_warning_features",
        "booking_exposure_warning",
        "pricing_population"
    ]

    constant_columns.extend([
        column
        for column in optional_constant_columns
        if column in date_candidates.columns
    ])

    for scenario in OPTIMIZATION_SCENARIOS:
        constant_columns.append(
            f"{scenario}_reference_revenue"
        )

    for column in constant_columns:

        if date_candidates[column].nunique(
            dropna=False
        ) != 1:

            raise ValueError(
                f"{column} must not vary within a stay date."
            )

    reference_rows = date_candidates.loc[
        date_candidates["is_reference_price"]
    ]

    if len(reference_rows) != 1:
        raise ValueError(
            "Each stay date requires exactly one "
            "reference candidate."
        )

    reference_row = reference_rows.iloc[0]

    reference_price = float(
        reference_row["reference_price"]
    )

    # Independently regenerate the complete permitted grid.

    expected_prices = generate_candidate_prices(
        reference_price,
        assumptions
    )

    actual_prices = np.sort(
        date_candidates["candidate_price"].to_numpy(float)
    )

    if (
        len(actual_prices) != len(expected_prices)
        or not np.array_equal(
            actual_prices,
            expected_prices
        )
    ):

        raise ValueError(
            "Candidate grid is incomplete or contains "
            "prices outside the permitted grid."
        )

    # Reconstruct price-adjusted demand from the
    # reference demand and specified elasticity.

    expected_response = generate_price_response(
        reference_price,
        float(
            reference_row["lower_price_adjusted_demand"]
        ),
        float(
            reference_row["baseline_price_adjusted_demand"]
        ),
        float(
            reference_row["upper_price_adjusted_demand"]
        ),
        assumptions
    ).sort_values("candidate_price").reset_index(drop=True)

    actual_response = date_candidates.sort_values(
        "candidate_price"
    ).reset_index(drop=True)

    for scenario in OPTIMIZATION_SCENARIOS:

        column = f"{scenario}_price_adjusted_demand"

        if not np.allclose(
            actual_response[column],
            expected_response[column],
            atol=NUMERIC_ATOL,
            rtol=NUMERIC_RTOL
        ):
            raise ValueError(
                f"{scenario} price-adjusted demand does not "
                "reconcile with the elasticity assumption."
            )

    search_space = validate_price_search_space(
        reference_price,
        assumptions
    )

    return reference_row, search_space


def select_revenue_maximizing_candidate(
    date_candidates,
    scenario="baseline"
):

    if scenario not in OPTIMIZATION_SCENARIOS:
        raise ValueError(
            "Scenario must be lower, baseline or upper."
        )

    revenue_column = f"{scenario}_incremental_revenue"

    maximum_revenue = float(
        date_candidates[revenue_column].max()
    )

    equivalent = date_candidates.loc[
        np.isclose(
            date_candidates[revenue_column],
            maximum_revenue,
            atol=OPTIMIZATION_REVENUE_ATOL,
            rtol=OPTIMIZATION_REVENUE_RTOL
        )
    ].copy()

    equivalent["_reference_distance"] = (
        equivalent["candidate_price"]
        - equivalent["reference_price"]
    ).abs()

    selected = equivalent.sort_values(
        ["_reference_distance", "candidate_price"],
        ascending=[True, True],
        kind="mergesort"
    ).iloc[0].drop(
        labels=["_reference_distance"]
    )

    return {
        "selected_candidate": selected,
        "maximum_revenue": maximum_revenue,
        "equivalent_candidate_count": len(equivalent)
    }


def calculate_optimization_percentage(value, reference):

    value = float(value)
    reference = float(reference)

    if reference == 0:
        return np.nan, False

    with np.errstate(
        over="ignore",
        invalid="ignore",
        divide="ignore"
    ):

        percentage = (
            np.divide(value - reference, reference)
            * 100
        )

    if not np.isfinite(percentage):
        raise ValueError(
            "Percentage change exceeds the supported "
            "numerical range."
        )

    return float(percentage), True


def _optimize_validated_date(
    date_candidates,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):

    reference_row, search_space = (
        validate_date_candidate_group(
            date_candidates,
            assumptions
        )
    )

    reference_price = float(
        reference_row["reference_price"]
    )

    reference_demand = float(
        reference_row["baseline_price_adjusted_demand"]
    )

    conflict = bool(
        reference_row["expected_capacity_conflict"]
    )

    sold_out = bool(
        reference_row["no_available_inventory"]
    )

    support_warning = bool(
        reference_row["historical_support_review_required"]
    )

    baseline_optimum = (
        select_revenue_maximizing_candidate(
            date_candidates,
            scenario="baseline"
        )
    )

    actionable = True

    if conflict:

        selected = reference_row
        actionable = False

        status = "Blocked: expected capacity conflict"
        action = "No recommendation"

        explanation = (
            "Expected retained reservations exceed assumed "
            "capacity. Review reservation exposure before "
            "changing prices."
        )

    elif sold_out:

        selected = reference_row
        actionable = False

        status = "Blocked: no available inventory"
        action = "No recommendation"

        explanation = (
            "No expected inventory remains for additional "
            "sales. A price change cannot generate additional "
            "modeled room revenue."
        )

    elif reference_demand == 0:

        selected = reference_row
        actionable = False

        status = "No actionable baseline demand"
        action = "No recommendation"

        explanation = (
            "The baseline forecast contains zero additional "
            "demand. There is insufficient modeled evidence "
            "to recommend a price change."
        )

    else:

        selected = baseline_optimum["selected_candidate"]

        selected_price = float(
            selected["candidate_price"]
        )

        if selected_price == reference_price:

            status = "Reference price preferred"
            action = "Maintain reference price"

            explanation = (
                "The reference price maximizes simulated "
                "revenue or is financially equivalent to "
                "the best candidate."
            )

        elif selected_price < reference_price:

            status = "Conditional price recommendation"
            action = "Decrease price"

            explanation = (
                "A lower price maximizes baseline simulated "
                "incremental revenue under the specified "
                "elasticity and inventory assumptions."
            )

        else:

            status = "Conditional price recommendation"
            action = "Increase price"

            explanation = (
                "A higher price maximizes baseline simulated "
                "incremental revenue under the specified "
                "elasticity and inventory assumptions."
            )

    selected_price = float(
        selected["candidate_price"]
    )

    minimum_price = float(
        search_space["minimum_price"]
    )

    maximum_price = float(
        search_space["maximum_price"]
    )

    at_minimum = selected_price == minimum_price
    at_maximum = selected_price == maximum_price

    if not actionable:
        boundary_status = "Not applicable"

    elif at_minimum and at_maximum:
        boundary_status = "Fixed permitted price"

    elif at_minimum:
        boundary_status = "Minimum permitted price"

    elif at_maximum:
        boundary_status = "Maximum permitted price"

    else:
        boundary_status = "Interior candidate price"

    price_change_pct, _ = (
        calculate_optimization_percentage(
            selected_price,
            reference_price
        )
    )

    result = {
        "stay_date":
            reference_row["stay_date"],

        "decision_date":
            reference_row["decision_date"],

        "reference_price":
            reference_price,

        "recommended_price":
            selected_price if actionable else np.nan,

        "evaluated_price":
            selected_price,

        "price_change":
            selected_price - reference_price,

        "price_change_pct":
            price_change_pct,

        "minimum_permitted_price":
            minimum_price,

        "maximum_permitted_price":
            maximum_price,

        "candidate_count":
            len(date_candidates),

        "equivalent_baseline_candidate_count":
            baseline_optimum["equivalent_candidate_count"],

        "assumed_hotel_capacity":
            int(reference_row["assumed_hotel_capacity"]),

        "assumed_price_elasticity":
            float(assumptions.price_elasticity),

        "expected_retained_reservations":
            float(reference_row["expected_retained_reservations"]),

        "available_inventory":
            float(reference_row["available_inventory"]),

        "expected_capacity_conflict":
            conflict,

        "no_available_inventory":
            sold_out,

        "pricing_recommendation_eligible":
            bool(reference_row["pricing_recommendation_eligible"]),

        "actionable_recommendation":
            actionable,

        "recommendation_status":
            status,

        "recommended_action":
            action,

        "pricing_boundary_status":
            boundary_status,

        "historical_support_review_required":
            support_warning,

        "historical_support_warning_features":
            reference_row.get(
                "historical_support_warning_features",
                ""
            ),

        "booking_exposure_warning":
            bool(reference_row.get(
                "booking_exposure_warning",
                False
            )),

        "human_pricing_review_required":
            True,

        "automatic_price_execution_authorized":
            False,

        "recommendation_explanation":
            explanation
    }

    # Evaluate all three demand scenarios at the
    # same baseline-selected candidate price.

    for scenario in OPTIMIZATION_SCENARIOS:

        selected_revenue = float(
            selected[f"{scenario}_incremental_revenue"]
        )

        reference_revenue = float(
            reference_row[f"{scenario}_reference_revenue"]
        )

        selected_sales = float(
            selected[f"{scenario}_expected_additional_sales"]
        )

        selected_demand = float(
            selected[f"{scenario}_price_adjusted_demand"]
        )

        revenue_change_pct, percentage_defined = (
            calculate_optimization_percentage(
                selected_revenue,
                reference_revenue
            )
        )

        scenario_optimum = (
            select_revenue_maximizing_candidate(
                date_candidates,
                scenario=scenario
            )
        )

        scenario_maximum_revenue = (
            scenario_optimum["maximum_revenue"]
        )

        opportunity_cost = max(
            scenario_maximum_revenue - selected_revenue,
            0.0
        )

        result.update({

            f"{scenario}_reference_demand":
                float(reference_row[
                    f"{scenario}_price_adjusted_demand"
                ]),

            f"{scenario}_selected_demand":
                selected_demand,

            f"{scenario}_reference_sales":
                float(reference_row[
                    f"{scenario}_expected_additional_sales"
                ]),

            f"{scenario}_selected_sales":
                selected_sales,

            f"{scenario}_selected_unserved_demand":
                max(selected_demand - selected_sales, 0.0),

            f"{scenario}_remaining_inventory":
                max(
                    result["available_inventory"] - selected_sales,
                    0.0
                ),

            f"{scenario}_reference_revenue":
                reference_revenue,

            f"{scenario}_selected_revenue":
                selected_revenue,

            f"{scenario}_revenue_change":
                selected_revenue - reference_revenue,

            f"{scenario}_revenue_change_pct":
                revenue_change_pct,

            f"{scenario}_revenue_change_pct_defined":
                percentage_defined,

            f"{scenario}_selected_inventory_constrained":
                bool(selected[
                    f"{scenario}_price_adjusted_inventory_constrained"
                ]),

            f"{scenario}_scenario_optimal_price":
                float(
                    scenario_optimum[
                        "selected_candidate"
                    ]["candidate_price"]
                ) if actionable else np.nan,

            f"{scenario}_scenario_maximum_revenue":
                scenario_maximum_revenue,

            f"{scenario}_scenario_opportunity_cost":
                opportunity_cost if actionable else np.nan
        })

    result["baseline_optimality_gap"] = (

        max(
            baseline_optimum["maximum_revenue"]
            - result["baseline_selected_revenue"],
            0.0
        )

        if actionable else np.nan
    )

    result["scenario_revenue_downside_warning"] = (
        result["lower_revenue_change"]
        < -OPTIMIZATION_REVENUE_ATOL

        or result["upper_revenue_change"]
        < -OPTIMIZATION_REVENUE_ATOL
    )

    result["selected_price_optimal_across_scenarios"] = (
        actionable

        and all(
            result[
                f"{scenario}_scenario_opportunity_cost"
            ] <= OPTIMIZATION_REVENUE_ATOL

            for scenario in OPTIMIZATION_SCENARIOS
        )
    )

    warnings = []

    if support_warning:
        warnings.append(
            "Historical predictor support review required."
        )

    if result["booking_exposure_warning"]:
        warnings.append(
            "Existing booking exposure requires review."
        )

    if actionable and (at_minimum or at_maximum):
        warnings.append(
            "Selected price reaches a pricing guardrail."
        )

    if result["scenario_revenue_downside_warning"]:
        warnings.append(
            "An alternative demand scenario produces "
            "lower simulated revenue than its reference."
        )

    if conflict:
        warnings.append(
            "Expected capacity conflict blocks recommendation."
        )

    elif sold_out:
        warnings.append(
            "No expected available inventory."
        )

    elif reference_demand == 0:
        warnings.append(
            "Zero baseline demand; no actionable price change."
        )

    result["recommendation_warnings"] = (
        " | ".join(warnings)
        if warnings
        else "No additional warning detected."
    )

    result["business_limitation"] = (
        "Conditional simulated incremental revenue. "
        "Elasticity and capacity are assumptions. "
        "Realized revenue improvement is not established."
    )

    return result


def optimize_stay_date(
    date_candidates,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):

    assumptions = validate_pricing_assumptions(
        assumptions
    )

    validated = validate_optimization_population(
        date_candidates,
        assumptions
    )

    return _optimize_validated_date(
        validated,
        assumptions
    )


def interpret_price_recommendation(recommendation):

    reference_price = float(
        recommendation["reference_price"]
    )

    recommended_price = recommendation[
        "recommended_price"
    ]

    actionable = bool(
        recommendation["actionable_recommendation"]
    )

    if actionable:

        price_interpretation = (
            f"Reference price: {reference_price:,.2f}; "
            f"conditional recommended price: "
            f"{recommended_price:,.2f} "
            f"({recommendation['price_change_pct']:+.2f}%)."
        )

    else:

        price_interpretation = (
            "No actionable price recommendation. "
            "The reference price is retained only "
            "for financial comparison."
        )

    reference_revenue = recommendation[
        "baseline_reference_revenue"
    ]

    selected_revenue = recommendation[
        "baseline_selected_revenue"
    ]

    revenue_change = recommendation[
        "baseline_revenue_change"
    ]

    if recommendation[
        "baseline_revenue_change_pct_defined"
    ]:

        percentage_text = (
            f"{recommendation['baseline_revenue_change_pct']:+.2f}%"
        )

    else:
        percentage_text = (
            "N/A because reference revenue is zero"
        )

    return {

        "Decision":
            recommendation["recommended_action"],

        "Status":
            recommendation["recommendation_status"],

        "Price Interpretation":
            price_interpretation,

        "Revenue Interpretation":
            (
                f"Simulated incremental revenue changes from "
                f"{reference_revenue:,.2f} to "
                f"{selected_revenue:,.2f} source currency units. "
                f"Difference: {revenue_change:+,.2f}; "
                f"percentage: {percentage_text}."
            ),

        "Inventory Interpretation":
            (
                f"Expected available inventory: "
                f"{recommendation['available_inventory']:.2f} rooms. "
                f"Expected additional sales: "
                f"{recommendation['baseline_selected_sales']:.2f}."
            ),

        "Business Rationale":
            recommendation["recommendation_explanation"],

        "Warnings":
            recommendation["recommendation_warnings"],

        "Limitation":
            recommendation["business_limitation"],

        "Required Action":
            "Revenue manager review before any price execution."
    }


def business_percentage_change(value, reference):

    value = float(value)
    reference = float(reference)

    if not np.isfinite([value, reference]).all():
        raise ValueError(
            "Business comparison values must be finite."
        )

    if reference == 0:
        return np.nan

    return (value - reference) / reference * 100


def evaluate_recommendation_robustness(
    recommendation
):

    actionable = bool(
        recommendation["actionable_recommendation"]
    )

    evaluated_price = float(
        recommendation["evaluated_price"]
    )

    reference_price = float(
        recommendation["reference_price"]
    )

    scenario_rows = []

    for scenario in ROBUSTNESS_SCENARIOS:

        reference_revenue = float(
            recommendation[
                f"{scenario}_reference_revenue"
            ]
        )

        selected_revenue = float(
            recommendation[
                f"{scenario}_selected_revenue"
            ]
        )

        maximum_revenue = float(
            recommendation[
                f"{scenario}_scenario_maximum_revenue"
            ]
        )

        scenario_optimal_price = float(
            recommendation[
                f"{scenario}_scenario_optimal_price"
            ]
        )

        opportunity_cost = (

            max(
                maximum_revenue - selected_revenue,
                0.0
            )

            if actionable

            else np.nan
        )

        revenue_change = (
            selected_revenue - reference_revenue
        )

        scenario_optimal = (

            opportunity_cost <= ROBUSTNESS_ATOL

            if actionable

            else False
        )

        scenario_rows.append({

            "stay_date":
                recommendation["stay_date"],

            "decision_date":
                recommendation["decision_date"],

            "pricing_population":
                recommendation["pricing_population"],

            "configuration_id":
                recommendation.get(
                    "configuration_id",
                    "DEFAULT"
                ),

            "assumed_price_elasticity":
                recommendation["assumed_price_elasticity"],

            "assumed_hotel_capacity":
                recommendation["assumed_hotel_capacity"],

            "demand_scenario":
                scenario,

            "reference_price":
                reference_price,

            "evaluated_price":
                evaluated_price,

            "reference_demand":
                recommendation[
                    f"{scenario}_reference_demand"
                ],

            "selected_demand":
                recommendation[
                    f"{scenario}_selected_demand"
                ],

            "available_inventory":
                recommendation["available_inventory"],

            "expected_additional_sales":
                recommendation[
                    f"{scenario}_selected_sales"
                ],

            "unserved_demand":
                recommendation[
                    f"{scenario}_selected_unserved_demand"
                ],

            "reference_revenue":
                reference_revenue,

            "selected_revenue":
                selected_revenue,

            "revenue_change":
                revenue_change,

            "revenue_change_pct":
                business_percentage_change(
                    selected_revenue,
                    reference_revenue
                ),

            "scenario_optimal_price":
                scenario_optimal_price,

            "scenario_maximum_revenue":
                maximum_revenue,

            "scenario_opportunity_cost":
                opportunity_cost,

            "scenario_opportunity_cost_pct":

                (
                    opportunity_cost
                    / maximum_revenue * 100
                )

                if actionable and maximum_revenue > 0

                else np.nan,

            "selected_price_scenario_optimal":
                scenario_optimal,

            "scenario_revenue_downside":
                revenue_change < -ROBUSTNESS_ATOL,

            "inventory_constrained":
                recommendation[
                    f"{scenario}_selected_inventory_constrained"
                ],

            "actionable_recommendation":
                actionable,

            "historical_support_review_required":
                recommendation[
                    "historical_support_review_required"
                ],

            "human_pricing_review_required":
                True,

            "automatic_price_execution_authorized":
                False
        })

    return scenario_rows


def summarize_date_robustness(
    uncertainty_population
):

    rows = []

    grouping_columns = [

        "configuration_id",

        "pricing_population",

        "stay_date"
    ]

    for keys, group in uncertainty_population.groupby(

        grouping_columns,

        sort=False
    ):

        configuration_id, population, stay_date = keys

        if len(group) != 3:

            raise ValueError(
                "Each date requires three demand scenarios."
            )

        if set(group["demand_scenario"]) != set(
            ROBUSTNESS_SCENARIOS
        ):

            raise ValueError(
                "Demand scenarios are incomplete."
            )

        scenarios = group.set_index(
            "demand_scenario"
        )

        baseline = scenarios.loc["baseline"]

        actionable = bool(
            baseline["actionable_recommendation"]
        )

        optimal_scenario_count = int(

            group[
                "selected_price_scenario_optimal"
            ].sum()
        )

        downside_count = int(

            group[
                "scenario_revenue_downside"
            ].sum()
        )

        worst_revenue_change = float(

            group["revenue_change"].min()
        )

        maximum_opportunity_cost = (

            float(
                group[
                    "scenario_opportunity_cost"
                ].max()
            )

            if actionable

            else np.nan
        )

        if not actionable:

            robustness_status = (
                "No actionable recommendation"
            )

        elif downside_count > 0:

            robustness_status = (
                "Potential revenue downside"
            )

        elif optimal_scenario_count == 3:

            robustness_status = (
                "Optimal across all scenarios"
            )

        else:

            robustness_status = (
                "No scenario downside; opportunity cost exists"
            )

        rows.append({

            "configuration_id":
                configuration_id,

            "pricing_population":
                population,

            "stay_date":
                stay_date,

            "decision_date":
                baseline["decision_date"],

            "assumed_price_elasticity":
                baseline["assumed_price_elasticity"],

            "assumed_hotel_capacity":
                baseline["assumed_hotel_capacity"],

            "reference_price":
                baseline["reference_price"],

            "evaluated_price":
                baseline["evaluated_price"],

            "lower_reference_demand":
                scenarios.loc[
                    "lower", "reference_demand"
                ],

            "baseline_reference_demand":
                scenarios.loc[
                    "baseline", "reference_demand"
                ],

            "upper_reference_demand":
                scenarios.loc[
                    "upper", "reference_demand"
                ],

            "lower_selected_revenue":
                scenarios.loc[
                    "lower", "selected_revenue"
                ],

            "baseline_selected_revenue":
                baseline["selected_revenue"],

            "upper_selected_revenue":
                scenarios.loc[
                    "upper", "selected_revenue"
                ],

            "lower_revenue_change":
                scenarios.loc[
                    "lower", "revenue_change"
                ],

            "baseline_revenue_change":
                baseline["revenue_change"],

            "upper_revenue_change":
                scenarios.loc[
                    "upper", "revenue_change"
                ],

            "selected_revenue_scenario_range":

                group["selected_revenue"].max()

                - group["selected_revenue"].min(),

            "worst_scenario_revenue_change":
                worst_revenue_change,

            "maximum_scenario_opportunity_cost":
                maximum_opportunity_cost,

            "optimal_scenario_count":
                optimal_scenario_count,

            "downside_scenario_count":
                downside_count,

            "optimal_across_all_scenarios":
                actionable and optimal_scenario_count == 3,

            "no_revenue_downside_across_scenarios":
                downside_count == 0,

            "actionable_recommendation":
                actionable,

            "historical_support_review_required":
                baseline[
                    "historical_support_review_required"
                ],

            "robustness_status":
                robustness_status,

            "human_pricing_review_required":
                True
        })

    return pd.DataFrame(rows)


def interpret_recommendation_uncertainty(
    robustness_row
):

    status = robustness_row["robustness_status"]

    actionable = bool(
        robustness_row["actionable_recommendation"]
    )

    support_warning = bool(
        robustness_row[
            "historical_support_review_required"
        ]
    )

    downside_count = int(
        robustness_row["downside_scenario_count"]
    )

    messages = []

    if not actionable:

        messages.append(

            "No actionable pricing recommendation. "
            "Review inventory and baseline demand."
        )

    elif downside_count > 0:

        messages.append(

            f"The evaluated price produces lower simulated "
            f"revenue than reference pricing in "
            f"{downside_count} of three demand scenarios."
        )

    elif robustness_row["optimal_across_all_scenarios"]:

        messages.append(

            "The evaluated price maximizes simulated revenue "
            "across all three modeled demand scenarios."
        )

    else:

        messages.append(

            "The evaluated price does not reduce simulated "
            "revenue relative to reference pricing in the "
            "three scenarios, but another price may perform "
            "better in at least one scenario."
        )

    if support_warning:

        messages.append(

            "One or more predictors are outside historical "
            "training ranges. Additional managerial review "
            "is required."
        )

    messages.append(

        f"Historical empirical forecast coverage was "
        f"{EMPIRICAL_TEST_COVERAGE:.2f}%. "
        "Future coverage is not guaranteed."
    )

    messages.append(

        "Financial scenarios are not statistical "
        "revenue confidence intervals."
    )

    messages.append(

        "Human approval is required before changing prices."
    )

    return {

        "robustness_status": status,

        "actionable_recommendation": actionable,

        "scenario_downside_warning":
            downside_count > 0,

        "historical_support_warning":
            support_warning,

        "historical_empirical_coverage_pct":
            float(EMPIRICAL_TEST_COVERAGE),

        "future_coverage_guaranteed":
            False,

        "human_pricing_review_required":
            True,

        "automatic_price_execution_authorized":
            False,

        "interpretation":
            " ".join(messages)
    }


def validate_engine_request(
    user_inputs,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):

    if not isinstance(user_inputs, dict):

        raise ValueError(
            "Pricing inputs must be provided as a dictionary."
        )

    missing = [

        field

        for field in ENGINE_REQUIRED_USER_INPUTS

        if field not in user_inputs
    ]

    unexpected = [

        field

        for field in user_inputs

        if field not in ENGINE_REQUIRED_USER_INPUTS
    ]

    if missing:

        raise ValueError(

            "Missing required pricing inputs: "

            + ", ".join(missing)
        )

    if unexpected:

        raise ValueError(

            "Unsupported pricing inputs: "

            + ", ".join(map(str, unexpected))
        )

    validated_assumptions = (
        validate_pricing_assumptions(assumptions)
    )

    validated_input = build_pricing_input(
        **user_inputs
    )

    reference_price = float(

        validated_input.iloc[0][
            "historical_adr_30d"
        ]
    )

    search_space = validate_price_search_space(

        reference_price,

        validated_assumptions
    )

    # Validate the actual candidate grid before inference.

    candidate_prices = generate_candidate_prices(

        reference_price,

        validated_assumptions
    )

    if len(candidate_prices) > MAX_CANDIDATE_PRICES:

        raise ValueError(
            "Too many candidate prices. Increase the price increment."
        )

    # Validate the input-dependent inventory arithmetic
    # before invoking the forecasting model.
    #
    # Zero demand is used only for this preflight check.

    calculate_inventory_position(

        validated_input.iloc[0]["rooms_on_books"],

        validated_input.iloc[0][
            "historical_retention_rate"
        ],

        0.0,

        0.0,

        0.0,

        validated_assumptions
    )

    # Check whether elasticity produces a representable
    # response across the actual candidate price grid.

    with np.errstate(

        over="ignore",

        under="ignore",

        invalid="ignore",

        divide="ignore"
    ):

        response_factors = np.power(

            candidate_prices / reference_price,

            validated_assumptions.price_elasticity
        )

    if (

        not np.isfinite(response_factors).all()

        or (response_factors <= 0).any()
    ):

        raise ValueError(

            "The selected elasticity and price boundaries "

            "produce an unsupported numerical demand response. "

            "Use less extreme business assumptions."
        )

    return {

        "validated_input":
            validated_input,

        "validated_assumptions":
            validated_assumptions,

        "search_space":
            search_space,

        "candidate_prices":
            candidate_prices
    }


def build_engine_warnings(
    baseline,
    inventory,
    recommendation,
    robustness
):

    warnings = []

    def add_warning(
        code,
        severity,
        title,
        message
    ):

        warnings.append({

            "code": code,

            "severity": severity,

            "title": title,

            "message": message
        })

    if inventory["expected_capacity_conflict"]:

        add_warning(

            "CAPACITY_CONFLICT",

            "error",

            "Expected capacity conflict",

            "Expected retained reservations exceed assumed "

            "hotel capacity. No new pricing recommendation "

            "is available. Review existing reservations."
        )

    elif inventory["no_available_inventory"]:

        add_warning(

            "NO_AVAILABLE_INVENTORY",

            "warning",

            "No available inventory",

            "Expected retained reservations consume all "

            "assumed capacity. No new pricing recommendation "

            "is available."
        )

    if inventory["booking_exposure_warning"]:

        add_warning(

            "BOOKING_EXPOSURE",

            "warning",

            "Existing booking exposure",

            "Gross reservations exceed assumed capacity. "

            "Available inventory depends on the assumed "

            "historical retention rate."
        )

    if baseline["historical_support_review_required"]:

        add_warning(

            "HISTORICAL_SUPPORT",

            "warning",

            "Historical predictor support warning",

            "Outside historical training ranges: "

            + str(
                baseline[
                    "historical_support_warning_features"
                ]
            )

            + ". Additional managerial review is required."
        )

    if baseline["negative_prediction_clipped"]:

        add_warning(

            "NEGATIVE_FORECAST_CLIPPED",

            "warning",

            "Forecast adjusted to zero",

            "A negative raw demand prediction was clipped "

            "to zero under the frozen forecasting policy."
        )

    if baseline["baseline_demand"] == 0:

        add_warning(

            "ZERO_BASELINE_DEMAND",

            "warning",

            "No actionable baseline demand",

            "The baseline forecast contains no additional "

            "expected occupied rooms."
        )

    if robustness["downside_scenario_count"] > 0:

        add_warning(

            "SCENARIO_REVENUE_DOWNSIDE",

            "warning",

            "Potential simulated revenue downside",

            "The evaluated price produces less revenue than "

            "reference pricing in at least one modeled "

            "demand scenario."
        )

    if (

        recommendation["actionable_recommendation"]

        and robustness[
            "maximum_scenario_opportunity_cost"
        ] > ENGINE_ATOL
    ):

        add_warning(

            "SCENARIO_OPPORTUNITY_COST",

            "warning",

            "Scenario-dependent optimal price",

            "A different candidate price produces higher "

            "simulated revenue in at least one demand scenario."
        )

    if recommendation[
        "baseline_selected_inventory_constrained"
    ]:

        add_warning(

            "INVENTORY_CONSTRAINT",

            "info",

            "Inventory-constrained sales",

            "Expected baseline demand at the evaluated price "

            "exceeds available inventory."
        )

    if recommendation["pricing_boundary_status"] in (

        "Minimum permitted price",

        "Maximum permitted price"
    ):

        add_warning(

            "PRICE_GUARDRAIL",

            "info",

            "Price guardrail reached",

            "The recommended price is at a permitted price "

            "boundary. This does not establish an unrestricted "

            "market-optimal price."
        )

    add_warning(

        "ASSUMPTION_BASED_SIMULATION",

        "info",

        "Hypothetical business assumptions",

        "Price elasticity and hotel capacity are assumed "

        "business inputs. Historical ADR is a reference "

        "price proxy, not a verified current selling price."
    )

    add_warning(

        "FORECAST_UNCERTAINTY",

        "info",

        "Historical forecast coverage",

        f"Historical empirical forecast coverage was "

        f"{EMPIRICAL_TEST_COVERAGE:.2f}%. "

        "Future coverage is not guaranteed. Financial "

        "scenarios are not revenue confidence intervals."
    )

    add_warning(

        "HUMAN_REVIEW_REQUIRED",

        "info",

        "Human pricing approval required",

        "PriceSense provides conditional decision support. "

        "Automatic price execution is not authorized."
    )

    return warnings


def build_engine_kpis(
    baseline,
    inventory,
    recommendation,
    robustness
):

    actionable = bool(

        recommendation["actionable_recommendation"]
    )

    return {

        "reference_price":

            float(recommendation["reference_price"]),

        "recommended_price":

            float(recommendation["recommended_price"])

            if actionable

            else None,

        "evaluated_price":

            float(recommendation["evaluated_price"]),

        "price_change_pct":

            float(recommendation["price_change_pct"])

            if actionable

            else None,

        "baseline_demand":

            float(baseline["baseline_demand"]),

        "lower_demand":

            float(baseline["lower_demand"]),

        "upper_demand":

            float(baseline["upper_demand"]),

        "expected_retained_reservations":

            float(
                inventory[
                    "expected_retained_reservations"
                ]
            ),

        "available_inventory":

            float(inventory["available_inventory"]),

        "expected_additional_sales":

            float(
                recommendation[
                    "baseline_selected_sales"
                ]
            ),

        "reference_incremental_revenue":

            float(
                recommendation[
                    "baseline_reference_revenue"
                ]
            ),

        "simulated_incremental_revenue":

            float(
                recommendation[
                    "baseline_selected_revenue"
                ]
            ),

        "simulated_revenue_change":

            float(
                recommendation[
                    "baseline_revenue_change"
                ]
            ),

        "simulated_revenue_change_pct":

            float(
                recommendation[
                    "baseline_revenue_change_pct"
                ]
            )

            if recommendation[
                "baseline_revenue_change_pct_defined"
            ]

            else None,

        "lower_simulated_revenue":

            float(
                recommendation[
                    "lower_selected_revenue"
                ]
            ),

        "upper_simulated_revenue":

            float(
                recommendation[
                    "upper_selected_revenue"
                ]
            ),

        "worst_scenario_revenue_change":

            float(
                robustness[
                    "worst_scenario_revenue_change"
                ]
            ),

        "maximum_scenario_opportunity_cost":

            float(
                robustness[
                    "maximum_scenario_opportunity_cost"
                ]
            )

            if actionable

            else None,

        "historical_empirical_coverage_pct":

            float(EMPIRICAL_TEST_COVERAGE),

        "candidate_prices_evaluated":

            int(recommendation["candidate_count"]),

        "currency_label":

            CURRENCY_LABEL,

        "actionable_recommendation":

            actionable
    }


def validate_engine_result(result):

    required_components = {

        "schema_version",

        "validated_input",

        "assumptions",

        "baseline",

        "inventory",

        "candidate_simulation",

        "recommendation",

        "scenario_evaluations",

        "robustness",

        "benchmark_comparison",

        "kpis",

        "warnings",

        "interpretation",

        "decision_status",

        "human_pricing_review_required",

        "automatic_price_execution_authorized"
    }

    if not required_components.issubset(result):

        raise ValueError(
            "Integrated engine result is incomplete."
        )

    recommendation = result["recommendation"]

    kpis = result["kpis"]

    candidates = result["candidate_simulation"]

    scenarios = result["scenario_evaluations"]

    benchmarks = result["benchmark_comparison"]

    assumptions = result["assumptions"]

    actionable = bool(

        recommendation["actionable_recommendation"]
    )

    candidate_prices = candidates[
        "candidate_price"
    ].to_numpy(float)

    selected_revenue = recommendation[
        "baseline_selected_revenue"
    ]

    selected_sales = recommendation[
        "baseline_selected_sales"
    ]

    evaluated_price = recommendation[
        "evaluated_price"
    ]

    inventory = recommendation[
        "available_inventory"
    ]

    expected_inventory = max(

        assumptions["hotel_capacity"]

        - recommendation[
            "expected_retained_reservations"
        ],

        0
    )

    warning_codes = {

        warning["code"]

        for warning in result["warnings"]
    }

    checks = {

        "Required output components present":

            required_components.issubset(result),

        "One validated input":

            len(result["validated_input"]) == 1,

        "Three demand scenarios":

            len(scenarios) == 3

            and set(scenarios["demand_scenario"])

            == set(ROBUSTNESS_SCENARIOS),

        "Fifteen benchmark evaluations":

            len(benchmarks) == 15,

        "Candidate count reconciles":

            len(candidates)

            == recommendation["candidate_count"],

        "Candidate prices finite":

            np.isfinite(candidate_prices).all(),

        "Candidate prices positive":

            (candidate_prices > 0).all(),

        "Candidate prices unique":

            len(np.unique(candidate_prices))

            == len(candidate_prices),

        "Exactly one reference candidate":

            candidates["is_reference_price"].sum() == 1,

        "Inventory nonnegative":

            inventory >= 0,

        "Inventory reconciles":

            np.isclose(

                inventory,

                expected_inventory,

                atol=ENGINE_ATOL,

                rtol=0
            ),

        "Expected sales nonnegative":

            selected_sales >= 0,

        "Expected sales respect inventory":

            selected_sales <= inventory + ENGINE_ATOL,

        "Expected sales respect demand":

            selected_sales

            <= recommendation["baseline_selected_demand"]

            + ENGINE_ATOL,

        "Selected revenue reconciles":

            np.isclose(

                selected_revenue,

                evaluated_price * selected_sales,

                atol=ENGINE_ATOL,

                rtol=0
            ),

        "Baseline revenue not below reference":

            selected_revenue

            >= recommendation["baseline_reference_revenue"]

            - ENGINE_ATOL,

        "Recommended price validity":

            (

                kpis["recommended_price"] is not None

                and np.isfinite(
                    kpis["recommended_price"]
                )

                and recommendation["minimum_permitted_price"]

                - ENGINE_ATOL

                <= kpis["recommended_price"]

                <= recommendation["maximum_permitted_price"]

                + ENGINE_ATOL
            )

            if actionable

            else kpis["recommended_price"] is None,

        "Selected price exists in candidate grid":

            np.isclose(

                candidate_prices,

                evaluated_price,

                atol=ENGINE_ATOL,

                rtol=0
            ).any(),

        "Baseline optimality reconciles":

            recommendation["baseline_optimality_gap"]

            <= OPTIMIZATION_REVENUE_ATOL

            if actionable

            else True,

        "Historical support warning preserved":

            (

                "HISTORICAL_SUPPORT" in warning_codes
            )

            == bool(
                recommendation[
                    "historical_support_review_required"
                ]
            ),

        "Human review warning present":

            "HUMAN_REVIEW_REQUIRED" in warning_codes,

        "Human review mandatory":

            result["human_pricing_review_required"] is True,

        "Automatic execution unauthorized":

            result[
                "automatic_price_execution_authorized"
            ] is False,

        "Realized target excluded":

            all(

                TARGET_COLUMN not in frame.columns

                for frame in [

                    result["validated_input"],

                    candidates,

                    scenarios,

                    benchmarks
                ]
            )
    }

    validation = pd.DataFrame([

        {

            "Description": description,

            "Result": "PASS" if bool(passed) else "FAIL"
        }

        for description, passed in checks.items()
    ])

    failed = validation.loc[

        validation["Result"].ne("PASS")
    ]

    if not failed.empty:

        raise RuntimeError(

            "Pricing engine output validation failed: "

            + "; ".join(failed["Description"])
        )

    return validation


def _original_benchmark_evaluator(recommendation, strategy_name, assumptions=DEFAULT_PRICING_ASSUMPTIONS):
    assumptions = validate_pricing_assumptions(assumptions)
    if strategy_name not in BENCHMARK_STRATEGIES:
        raise ValueError('Unknown pricing benchmark strategy.')
    reference_price = float(recommendation['reference_price'])
    available_inventory = float(recommendation['available_inventory'])
    retained = float(recommendation['expected_retained_reservations'])
    capacity = assumptions.hotel_capacity
    actionable = bool(recommendation['actionable_recommendation'])
    search_space = validate_price_search_space(reference_price, assumptions)
    if not actionable:
        selected_price = reference_price
    elif strategy_name == 'PriceSense optimization':
        selected_price = float(recommendation['recommended_price'])
    else:
        selected_price = reference_price * BENCHMARK_STRATEGIES[strategy_name]
    minimum_price = search_space['minimum_price']
    maximum_price = search_space['maximum_price']
    if not np.isfinite(selected_price):
        raise ValueError('Benchmark price must be finite.')
    if selected_price <= 0:
        raise ValueError('Benchmark price must be positive.')
    if selected_price < minimum_price - NUMERIC_ATOL or selected_price > maximum_price + NUMERIC_ATOL:
        raise ValueError('Benchmark price is outside permitted guardrails.')
    price_ratio = selected_price / reference_price
    demand_factor = price_ratio ** assumptions.price_elasticity
    if not np.isfinite(demand_factor):
        raise ValueError('Benchmark demand response is not finite.')
    rows = []
    for scenario in BUSINESS_VALUE_SCENARIOS:
        reference_demand = float(recommendation[f'{scenario}_reference_demand'])
        adjusted_demand = reference_demand * demand_factor
        financial_result = calculate_capacity_constrained_revenue(selected_price, adjusted_demand, available_inventory)
        reference_revenue = float(recommendation[f'{scenario}_reference_revenue'])
        expected_sales = float(financial_result['expected_additional_sales'])
        revenue = float(financial_result['incremental_revenue'])
        total_occupancy = retained + expected_sales
        rows.append({'stay_date': recommendation['stay_date'], 'decision_date': recommendation['decision_date'], 'pricing_population': recommendation.get('pricing_population', 'Unspecified'), 'strategy': strategy_name, 'demand_scenario': scenario, 'reference_price': reference_price, 'evaluated_price': selected_price, 'price_change_pct': business_percentage_change(selected_price, reference_price), 'assumed_price_elasticity': assumptions.price_elasticity, 'assumed_hotel_capacity': capacity, 'expected_retained_reservations': retained, 'available_inventory': available_inventory, 'reference_demand': reference_demand, 'price_adjusted_demand': adjusted_demand, 'expected_additional_sales': expected_sales, 'unserved_demand': financial_result['unserved_demand'], 'remaining_inventory': financial_result['remaining_inventory'], 'expected_total_occupancy': total_occupancy, 'expected_utilization_pct': total_occupancy / capacity * 100, 'inventory_constrained': financial_result['price_adjusted_inventory_constrained'], 'reference_revenue': reference_revenue, 'simulated_incremental_revenue': revenue, 'revenue_change': revenue - reference_revenue, 'revenue_change_pct': business_percentage_change(revenue, reference_revenue), 'actionable_recommendation': actionable, 'historical_support_review_required': bool(recommendation['historical_support_review_required']), 'human_pricing_review_required': True, 'automatic_price_execution_authorized': False})
    return rows


def evaluate_benchmark_strategy(recommendation, strategy_name, assumptions=DEFAULT_PRICING_ASSUMPTIONS):
    assumptions = validate_pricing_assumptions(assumptions)
    if strategy_name not in BENCHMARK_STRATEGIES:
        raise ValueError('Unknown pricing benchmark strategy.')
    reference_price = float(recommendation['reference_price'])
    actionable = bool(recommendation['actionable_recommendation'])
    search_space = validate_price_search_space(reference_price, assumptions)
    multiplier = BENCHMARK_STRATEGIES[strategy_name]
    unavailable = False
    if actionable and multiplier is not None:
        proposed_price = reference_price * multiplier
        unavailable = proposed_price < search_space['minimum_price'] or proposed_price > search_space['maximum_price']
    if not unavailable:
        rows = _original_benchmark_evaluator(recommendation, strategy_name, assumptions)
        for row in rows:
            row['benchmark_available'] = True
            row['benchmark_status'] = 'Evaluated' if actionable else 'Reference fallback: no actionable recommendation'
        return rows
    rows = _original_benchmark_evaluator(recommendation, 'Reference pricing', assumptions)
    unavailable_fields = ['evaluated_price', 'price_change_pct', 'price_adjusted_demand', 'expected_additional_sales', 'unserved_demand', 'remaining_inventory', 'expected_total_occupancy', 'expected_utilization_pct', 'inventory_constrained', 'simulated_incremental_revenue', 'revenue_change', 'revenue_change_pct']
    for row in rows:
        row['strategy'] = strategy_name
        for field in unavailable_fields:
            row[field] = np.nan
        row['benchmark_available'] = False
        row['benchmark_status'] = 'Unavailable: outside permitted price guardrails'
    return rows


def run_pricing_engine(
    user_inputs,
    assumptions=DEFAULT_PRICING_ASSUMPTIONS
):

    """
    Generate one complete conditional pricing decision.

    Inputs:
        Six decision-time user inputs.
        Validated business assumptions.

    Outputs:
        Forecast, inventory, candidate simulations,
        conditional recommendation, benchmark results,
        uncertainty, warnings and application-ready KPIs.

    Does not retrain the model or execute prices.
    """

    request = validate_engine_request(

        user_inputs,

        assumptions
    )

    validated_input = request[
        "validated_input"
    ]

    assumptions = request[
        "validated_assumptions"
    ]

    # Stage 1: Approved demand forecasting.

    baseline_population = generate_baseline_population(

        validated_input,

        population_name="User scenario",

        expected_observations=1,

        assumptions=assumptions
    )

    baseline = baseline_population.iloc[0].to_dict()

    # Stage 2: Inventory.

    inventory_population = generate_inventory_population(

        baseline_population,

        assumptions
    )

    inventory = inventory_population.iloc[0].to_dict()

    # Stage 3: Candidate prices and price-adjusted demand.

    price_response = generate_price_response_population(

        inventory_population,

        assumptions
    )

    # Stage 4: Capacity-constrained financial simulation.

    candidate_simulation = simulate_revenue_population(

        price_response
    )

    # Stage 5: Conditional revenue optimization.

    recommendation = optimize_stay_date(

        candidate_simulation,

        assumptions
    )

    recommendation["pricing_population"] = "User scenario"

    # Stage 6: Forecast uncertainty.

    scenario_evaluations = pd.DataFrame(

        evaluate_recommendation_robustness(
            recommendation
        )
    )

    robustness = summarize_date_robustness(

        scenario_evaluations

    ).iloc[0].to_dict()

    # Stage 7: Rule-based benchmark comparison.

    benchmark_rows = []

    for strategy_name in BENCHMARK_STRATEGIES:

        benchmark_rows.extend(

            evaluate_benchmark_strategy(

                recommendation,

                strategy_name,

                assumptions
            )
        )

    benchmark_comparison = pd.DataFrame(
        benchmark_rows
    )

    # Stage 8: Application-ready interpretation.

    warnings = build_engine_warnings(

        baseline,

        inventory,

        recommendation,

        robustness
    )

    kpis = build_engine_kpis(

        baseline,

        inventory,

        recommendation,

        robustness
    )

    interpretation = {

        "forecast":

            interpret_pricing_baseline(baseline),

        "inventory":

            interpret_inventory_position(inventory),

        "pricing":

            interpret_price_recommendation(
                recommendation
            ),

        "uncertainty":

            interpret_recommendation_uncertainty(
                robustness
            )
    }

    if not recommendation[
        "actionable_recommendation"
    ]:

        decision_status = "No actionable recommendation"

    elif any(

        warning["severity"] in ("warning", "error")

        for warning in warnings
    ):

        decision_status = "Conditional recommendation with warnings"

    else:

        decision_status = "Conditional recommendation"

    result = {

        "schema_version":

            ENGINE_SCHEMA_VERSION,

        "validated_input":

            validated_input.copy(deep=True),

        "assumptions":

            asdict(assumptions),

        "baseline":

            baseline,

        "inventory":

            inventory,

        "candidate_simulation":

            candidate_simulation.copy(deep=True),

        "recommendation":

            recommendation,

        "scenario_evaluations":

            scenario_evaluations,

        "robustness":

            robustness,

        "benchmark_comparison":

            benchmark_comparison,

        "kpis":

            kpis,

        "warnings":

            warnings,

        "interpretation":

            interpretation,

        "decision_status":

            decision_status,

        "human_pricing_review_required":

            True,

        "automatic_price_execution_authorized":

            False
    }

    result["validation"] = validate_engine_result(
        result
    )

    return result


def build_engine_inputs_from_row(row):

    return {

        "stay_date":

            pd.Timestamp(
                row["stay_date"]
            ).strftime("%Y-%m-%d"),

        "rooms_on_books":

            int(row["rooms_on_books"]),

        "historical_demand_7d":

            float(row["historical_demand_7d"]),

        "historical_demand_30d":

            float(row["historical_demand_30d"]),

        "historical_adr_30d":

            float(row["historical_adr_30d"]),

        "historical_retention_rate":

            float(row["historical_retention_rate"])
    }
