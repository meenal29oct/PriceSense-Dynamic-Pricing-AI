"""PriceSense approved forecasting policies."""

import numpy as np
import pandas as pd

CANDIDATE_FEATURES = ['day_of_week', 'month', 'is_weekend', 'day_of_year', 'rooms_on_books', 'historical_demand_7d', 'historical_demand_30d', 'historical_adr_30d', 'historical_retention_rate']
TARGET_COLUMN = 'actual_new_occupied_rooms'

def validate_predictor_frame(
    X,
    expected_features=None
):
    """
    Validate forecasting predictor inputs.

    Reject invalid values but do not reject valid
    observations solely because they are outside
    historical training ranges.
    """

    if expected_features is None:
        expected_features = CANDIDATE_FEATURES

    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "Forecasting inputs must be a pandas DataFrame."
        )

    if X.empty:
        raise ValueError(
            "At least one forecasting observation is required."
        )

    if not X.columns.is_unique:
        raise ValueError(
            "Duplicate predictor names are not allowed."
        )

    missing_features = [
        feature
        for feature in expected_features
        if feature not in X.columns
    ]

    unexpected_features = [
        feature
        for feature in X.columns
        if feature not in expected_features
    ]

    if missing_features:
        raise ValueError(
            f"Missing predictors: {missing_features}"
        )

    if unexpected_features:
        raise ValueError(
            f"Unexpected predictors: {unexpected_features}"
        )

    validated = X.loc[
        :, expected_features
    ].copy()

    for feature in expected_features:

        if not pd.api.types.is_numeric_dtype(
            validated[feature]
        ):
            raise ValueError(
                f"{feature} must contain numeric values."
            )

        if (
            pd.api.types.is_bool_dtype(
                validated[feature]
            )
            and feature != "is_weekend"
        ):
            raise ValueError(
                f"{feature} cannot contain Boolean values."
            )

        if pd.api.types.is_complex_dtype(
            validated[feature]
        ):
            raise ValueError(
                f"{feature} must contain real numeric values."
            )

    if validated.isna().any().any():
        raise ValueError(
            "Missing forecasting values are not allowed."
        )

    validated = validated.astype(float)

    if not np.isfinite(
        validated.to_numpy()
    ).all():
        raise ValueError(
            "Forecasting inputs must be finite."
        )

    # Calendar feature domains

    calendar_domains = {
        "day_of_week": (0, 6),
        "month": (1, 12),
        "is_weekend": (0, 1),
        "day_of_year": (1, 366)
    }

    for feature, (
        minimum,
        maximum
    ) in calendar_domains.items():

        if feature not in validated.columns:
            continue

        values = validated[feature]

        if not values.between(
            minimum,
            maximum
        ).all():
            raise ValueError(
                f"{feature} must be between "
                f"{minimum} and {maximum}."
            )

        if not np.equal(
            values,
            np.floor(values)
        ).all():
            raise ValueError(
                f"{feature} must contain integer values."
            )

    # Weekend consistency

    if {
        "day_of_week",
        "is_weekend"
    }.issubset(validated.columns):

        expected_weekend = (
            validated["day_of_week"] >= 5
        ).astype(float)

        if not np.array_equal(
            validated["is_weekend"].to_numpy(),
            expected_weekend.to_numpy()
        ):
            raise ValueError(
                "Weekend indicator is inconsistent "
                "with day_of_week."
            )

    # Booking and historical demand domains

    nonnegative_features = [
        "rooms_on_books",
        "historical_demand_7d",
        "historical_demand_30d"
    ]

    for feature in nonnegative_features:

        if feature not in validated.columns:
            continue

        if validated[feature].lt(0).any():
            raise ValueError(
                f"{feature} cannot be negative."
            )

    if "rooms_on_books" in validated.columns:

        booked_rooms = validated["rooms_on_books"]

        if not np.equal(
            booked_rooms,
            np.floor(booked_rooms)
        ).all():
            raise ValueError(
                "Rooms on books must be a whole number."
            )

    # Historical ADR domain

    if "historical_adr_30d" in validated.columns:

        if validated[
            "historical_adr_30d"
        ].le(0).any():
            raise ValueError(
                "Historical ADR must be greater than zero."
            )

    # Retention probability domain

    if "historical_retention_rate" in validated.columns:

        if not validated[
            "historical_retention_rate"
        ].between(0, 1).all():
            raise ValueError(
                "Historical retention rate must "
                "be between 0 and 1."
            )

    return validated


def apply_nonnegative_prediction_policy(
    predictions
):
    """
    Preserve raw predictions and constrain operational
    forecasts to nonnegative expected room counts.

    No premature rounding or capacity clipping.
    """

    raw = np.asarray(
        predictions,
        dtype=float
    )

    if raw.ndim != 1:
        raise ValueError(
            "Predictions must be one-dimensional."
        )

    if raw.size == 0:
        raise ValueError(
            "Predictions cannot be empty."
        )

    if not np.isfinite(raw).all():
        raise ValueError(
            "Predictions must be finite."
        )

    operational = np.maximum(
        raw,
        0.0
    )

    return {
        "raw_predictions": raw.copy(),
        "predictions": operational,
        "negative_raw_count": int(
            (raw < 0).sum()
        ),
        "negative_raw_pct": float(
            100 * (raw < 0).mean()
        )
    }


def assess_predictor_support(
    predictor_frame,
    reference_ranges
):

    validated = validate_predictor_frame(
        predictor_frame
    )

    records = []

    for feature in CANDIDATE_FEATURES:

        bounds = reference_ranges[feature]

        below = validated[feature].lt(
            bounds["Training Minimum"]
        )

        above = validated[feature].gt(
            bounds["Training Maximum"]
        )

        outside = below | above

        records.append({
            "Feature": feature,

            "Training Minimum": (
                bounds["Training Minimum"]
            ),

            "Training Maximum": (
                bounds["Training Maximum"]
            ),

            "Input Minimum": validated[feature].min(),

            "Input Maximum": validated[feature].max(),

            "Below Training Range": int(below.sum()),

            "Above Training Range": int(above.sum()),

            "Outside Training Range": int(outside.sum()),

            "Outside Training Range Pct": (
                100 * outside.mean()
            ),

            "Review Required": bool(outside.any())
        })

    return pd.DataFrame(records)


def construct_demand_scenarios(
    baseline_demand,
    lower_adjustment,
    upper_adjustment
):

    values = [
        baseline_demand,
        lower_adjustment,
        upper_adjustment
    ]

    for value in values:

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(
                value,
                (int, float, np.integer, np.floating)
            )
            or not np.isfinite(value)
        ):
            raise ValueError(
                "Demand scenario inputs must be finite numbers."
            )

    if baseline_demand < 0:
        raise ValueError(
            "Baseline demand cannot be negative."
        )

    if lower_adjustment > 0:
        raise ValueError(
            "Lower adjustment must be zero or negative."
        )

    if upper_adjustment < 0:
        raise ValueError(
            "Upper adjustment must be zero or positive."
        )

    return {
        "lower_demand": float(
            max(0, baseline_demand + lower_adjustment)
        ),
        "baseline_demand": float(baseline_demand),
        "upper_demand": float(
            baseline_demand + upper_adjustment
        )
    }

