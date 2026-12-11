
"""
PriceSense shared analytical utilities.

Initial implementation:
Notebook 02 - Exploratory Data Analysis

Functions are designed for reuse in Notebook 03.
"""

import pandas as pd
import numpy as np


def expand_realized_room_nights(
    reservations,
    eligibility_column="eligible_realized_demand"
):
    """
    Expand eligible completed reservations into
    individual scheduled stay dates.

    Arrival date is included.
    Checkout date is excluded.

    One reservation represents one room.
    """

    required_columns = [
        "source_row_id",
        "arrival_date",
        "booking_date",
        "checkout_date",
        "status_date",
        "total_nights",
        "is_completed_stay",
        "reference_adr_value",
        "duplicate_beyond_first_flag",
        eligibility_column
    ]

    missing_columns = (
        set(required_columns)
        - set(reservations.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    eligibility = reservations[eligibility_column]

    if (
        not pd.api.types.is_bool_dtype(eligibility)
        or eligibility.isna().any()
    ):

        raise ValueError(
            "Eligibility column must contain "
            "nonmissing boolean values."
        )

    selected = reservations.loc[
        eligibility,
        list(dict.fromkeys(required_columns))
    ].copy().reset_index(drop=True)

    if selected.empty:

        return pd.DataFrame({
            "source_row_id": pd.Series(dtype="int64"),
            "stay_date": pd.Series(dtype="datetime64[ns]"),
            "arrival_date": pd.Series(dtype="datetime64[ns]"),
            "booking_date": pd.Series(dtype="datetime64[ns]"),
            "checkout_date": pd.Series(dtype="datetime64[ns]"),
            "status_date": pd.Series(dtype="datetime64[ns]"),
            "reference_adr_value": pd.Series(dtype="float64"),
            "duplicate_beyond_first_flag": pd.Series(dtype="bool"),
            "room_nights": pd.Series(dtype="int64")
        })

    if (
        selected["is_completed_stay"].isna().any()
        or not selected["is_completed_stay"].eq(True).all()
    ):

        raise ValueError(
            "Realized demand expansion requires "
            "completed reservations only."
        )

    if (
        selected["source_row_id"].isna().any()
        or not selected["source_row_id"].is_unique
    ):

        raise ValueError(
            "Source row identifiers must be "
            "unique and nonmissing."
        )

    for column in [
        "arrival_date",
        "booking_date",
        "checkout_date",
        "status_date"
    ]:

        selected[column] = pd.to_datetime(
            selected[column],
            errors="coerce"
        ).dt.normalize()

    if selected[
        [
            "arrival_date",
            "booking_date",
            "checkout_date",
            "status_date"
        ]
    ].isna().any().any():

        raise ValueError(
            "Eligible reservations contain invalid dates."
        )

    nights = pd.to_numeric(
        selected["total_nights"],
        errors="coerce"
    )

    valid_nights = (
        nights.notna()
        & np.isfinite(nights)
        & nights.gt(0)
        & nights.mod(1).eq(0)
    )

    if not valid_nights.all():

        raise ValueError(
            "Eligible stay durations must be "
            "positive integers."
        )

    scheduled_duration = (
        selected["checkout_date"]
        - selected["arrival_date"]
    ).dt.days

    if not scheduled_duration.eq(nights).all():

        raise ValueError(
            "Scheduled stay duration does not match "
            "arrival and checkout dates."
        )

    if selected["duplicate_beyond_first_flag"].isna().any():

        raise ValueError(
            "Duplicate indicator contains missing values."
        )

    nights_array = nights.to_numpy(dtype=np.int64)

    repeated_positions = np.repeat(
        np.arange(len(selected)),
        nights_array
    )

    group_starts = (
        np.cumsum(nights_array)
        - nights_array
    )

    day_offsets = (
        np.arange(nights_array.sum())
        - np.repeat(group_starts, nights_array)
    )

    expanded = selected.iloc[
        repeated_positions
    ].copy().reset_index(drop=True)

    expanded["stay_date"] = (
        expanded["arrival_date"]
        + pd.to_timedelta(day_offsets, unit="D")
    )

    expanded["room_nights"] = 1

    output_columns = [
        "source_row_id",
        "stay_date",
        "arrival_date",
        "booking_date",
        "checkout_date",
        "status_date",
        "reference_adr_value",
        "duplicate_beyond_first_flag",
        "room_nights"
    ]

    return expanded[output_columns]


def aggregate_daily_demand(room_nights):
    """
    Aggregate expanded room nights by stay date.

    Historical ADR statistics use only eligible,
    nonmissing reference ADR values.

    ADR coverage is reported separately.
    """

    required_columns = {
        "stay_date",
        "room_nights",
        "reference_adr_value"
    }

    missing_columns = (
        required_columns - set(room_nights.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing aggregation columns: "
            f"{sorted(missing_columns)}"
        )

    daily = (
        room_nights
        .groupby("stay_date", as_index=False)
        .agg(
            realized_room_nights=(
                "room_nights", "sum"
            ),
            mean_historical_adr=(
                "reference_adr_value", "mean"
            ),
            median_historical_adr=(
                "reference_adr_value", "median"
            ),
            room_nights_with_valid_adr=(
                "reference_adr_value", "count"
            )
        )
        .sort_values("stay_date")
        .reset_index(drop=True)
    )

    daily["adr_coverage_pct"] = (
        daily["room_nights_with_valid_adr"]
        .div(daily["realized_room_nights"])
        .mul(100)
    )

    return daily


def calculate_decision_dates(
    stay_dates,
    horizon_days=30
):
    """
    Calculate pricing decision dates relative
    to target stay dates.
    """

    if (
        isinstance(horizon_days, bool)
        or not isinstance(
            horizon_days, (int, np.integer)
        )
        or horizon_days < 0
    ):

        raise ValueError(
            "Forecast horizon must be a "
            "nonnegative integer."
        )

    dates = pd.to_datetime(
        pd.Series(stay_dates),
        errors="coerce"
    ).dt.normalize()

    if dates.isna().any():

        raise ValueError(
            "Invalid target stay dates."
        )

    return dates - pd.Timedelta(
        days=int(horizon_days)
    )


def classify_booking_activity(
    booking_dates,
    decision_dates,
    non_completion_event_dates
):
    """
    Classify reservations relative to the end-of-day
    historical decision cutoff.

    Active:
        Booking exists by the cutoff and no
        non-completion event has occurred by then.

    Future:
        Booking occurs after the cutoff.

    Inactive:
        Cancellation or no-show is recorded
        on or before the cutoff.

    Invalid:
        Missing required dates, malformed dates
        or non-completion event before booking.

    This function classifies timing only. It does not
    establish full snapshot eligibility or historical
    feature availability.
    """

    booking_raw = pd.Series(
        booking_dates
    ).reset_index(drop=True)

    decision_raw = pd.Series(
        decision_dates
    ).reset_index(drop=True)

    event_raw = pd.Series(
        non_completion_event_dates
    ).reset_index(drop=True)

    if not (
        len(booking_raw)
        == len(decision_raw)
        == len(event_raw)
    ):

        raise ValueError(
            "Input date arrays must have equal lengths."
        )

    booking = pd.to_datetime(
        booking_raw,
        errors="coerce"
    ).dt.normalize()

    decision = pd.to_datetime(
        decision_raw,
        errors="coerce"
    ).dt.normalize()

    event = pd.to_datetime(
        event_raw,
        errors="coerce"
    ).dt.normalize()

    malformed_event = (
        event_raw.notna()
        & event.isna()
    )

    invalid = (
        booking.isna()
        | decision.isna()
        | malformed_event
        | (
            event.notna()
            & event.lt(booking)
        )
    )

    future = booking.gt(decision)

    inactive = (
        event.notna()
        & event.le(decision)
    )

    classification = np.select(
        [
            invalid,
            future,
            inactive
        ],
        [
            "Invalid",
            "Future",
            "Inactive"
        ],
        default="Active"
    )

    return pd.Series(
        classification,
        name="booking_activity"
    )


def reconstruct_booking_snapshots(
    reservations,
    horizon=30,
    eligibility_column="eligible_booking_snapshot"
):
    """
    Reconstruct retrospective stay-date booking snapshots.

    Includes completed and non-completed reservations.

    Uses scheduled room nights and an end-of-day cutoff.

    Final outcomes are retrospective labels only.
    """

    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, (int, np.integer))
        or horizon < 1
        or horizon > 365
    ):
        raise ValueError(
            "Horizon must be an integer from 1 to 365."
        )

    required_columns = [
        "source_row_id",
        "arrival_date",
        "booking_date",
        "checkout_date",
        "status_date",
        "total_nights",
        "non_completion_event_date",
        "eligible_realized_demand",
        "duplicate_beyond_first_flag",
        eligibility_column
    ]

    required_columns = list(
        dict.fromkeys(required_columns)
    )

    missing = (
        set(required_columns)
        - set(reservations.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    for column in [
        eligibility_column,
        "eligible_realized_demand",
        "duplicate_beyond_first_flag"
    ]:

        if (
            not pd.api.types.is_bool_dtype(
                reservations[column]
            )
            or reservations[column].isna().any()
        ):
            raise ValueError(
                f"{column} must contain nonmissing "
                "boolean values."
            )

    selected = (
        reservations.loc[
            reservations[eligibility_column],
            required_columns
        ]
        .copy()
        .reset_index(drop=True)
    )

    if (
        selected["source_row_id"].isna().any()
        or not selected["source_row_id"].is_unique
    ):
        raise ValueError(
            "Source row IDs must be unique and nonmissing."
        )

    date_columns = [
        "arrival_date",
        "booking_date",
        "checkout_date",
        "status_date",
        "non_completion_event_date"
    ]

    for column in date_columns:

        original_nonmissing = selected[column].notna()

        selected[column] = pd.to_datetime(
            selected[column],
            errors="coerce"
        ).dt.normalize()

        if (
            original_nonmissing
            & selected[column].isna()
        ).any():
            raise ValueError(
                f"Invalid date in {column}."
            )

    mandatory_dates = [
        "arrival_date",
        "booking_date",
        "checkout_date",
        "status_date"
    ]

    if selected[mandatory_dates].isna().any().any():
        raise ValueError(
            "Eligible reservations contain missing dates."
        )

    nights = pd.to_numeric(
        selected["total_nights"],
        errors="coerce"
    )

    valid_nights = (
        nights.notna()
        & np.isfinite(nights)
        & nights.gt(0)
        & nights.mod(1).eq(0)
    )

    if not valid_nights.all():
        raise ValueError(
            "Stay duration must be a positive integer."
        )

    actual_duration = (
        selected["checkout_date"]
        - selected["arrival_date"]
    ).dt.days

    if not actual_duration.eq(nights).all():
        raise ValueError(
            "Stay duration does not match scheduled dates."
        )

    if (
        selected["booking_date"]
        > selected["arrival_date"]
    ).any():
        raise ValueError(
            "Booking date cannot follow arrival."
        )

    if (
        selected["status_date"]
        < selected["booking_date"]
    ).any():
        raise ValueError(
            "Status date cannot precede booking."
        )

    invalid_event = (
        selected["non_completion_event_date"].notna()
        & (
            selected["non_completion_event_date"]
            < selected["booking_date"]
        )
    )

    if invalid_event.any():
        raise ValueError(
            "Non-completion event precedes booking."
        )

    if (
        selected["eligible_realized_demand"]
        & selected["non_completion_event_date"].notna()
    ).any():
        raise ValueError(
            "Realized demand conflicts with "
            "non-completion event."
        )

    nights_array = nights.to_numpy(dtype=np.int64)

    repeated_positions = np.repeat(
        np.arange(len(selected)),
        nights_array
    )

    group_starts = (
        np.cumsum(nights_array)
        - nights_array
    )

    day_offsets = (
        np.arange(nights_array.sum())
        - np.repeat(group_starts, nights_array)
    )

    expanded = (
        selected.iloc[repeated_positions]
        .copy()
        .reset_index(drop=True)
    )

    expanded["stay_date"] = (
        expanded["arrival_date"]
        + pd.to_timedelta(day_offsets, unit="D")
    )

    expanded["decision_date"] = (
        expanded["stay_date"]
        - pd.Timedelta(days=int(horizon))
    )

    future = (
        expanded["booking_date"]
        > expanded["decision_date"]
    )

    inactive = (
        ~future
        & expanded["non_completion_event_date"].notna()
        & (
            expanded["non_completion_event_date"]
            <= expanded["decision_date"]
        )
    )

    active = ~future & ~inactive

    expanded["snapshot_status"] = np.select(
        [future, inactive],
        ["Future booking", "Inactive before cutoff"],
        default="Active at cutoff"
    )

    expanded["rooms_on_books"] = active.astype("int64")

    expanded["inactive_before_cutoff"] = (
        inactive.astype("int64")
    )

    expanded["future_scheduled_rooms"] = (
        future.astype("int64")
    )

    realized = expanded["eligible_realized_demand"]

    expanded["actual_retained_rooms"] = (
        active & realized
    ).astype("int64")

    expanded["actual_new_occupied_rooms"] = (
        future & realized
    ).astype("int64")

    expanded["actual_nonretained_rooms"] = (
        active & ~realized
    ).astype("int64")

    expanded["actual_total_realized_rooms"] = (
        realized.astype("int64")
    )

    # Conservative retrospective outcome availability.
    # A scheduled cohort is not considered mature
    # before its scheduled checkout and final status.

    expanded["outcome_available_date"] = (
        expanded[
            ["checkout_date", "status_date"]
        ].max(axis=1)
    )

    return expanded
