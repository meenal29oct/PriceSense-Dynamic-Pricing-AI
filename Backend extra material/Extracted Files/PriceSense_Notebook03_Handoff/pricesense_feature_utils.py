"""PriceSense verified feature engineering utilities."""

import pandas as pd

import numpy as np

from pathlib import Path

FORECAST_HORIZON = 30

DEMAND_LOOKBACK_DAYS = 30

DEMAND_REPORTING_LAG_DAYS = 45

ADR_LOOKBACK_DAYS = 30

RETENTION_LOOKBACK_DAYS = 90

MINIMUM_HISTORICAL_DATES = 14

MINIMUM_SAME_WEEKDAY_DATES = 4

MINIMUM_RETENTION_DATES = 14

MINIMUM_HISTORICAL_BOOKED_ROOMS = 100

REQUIRE_COMPLETE_DEMAND_WINDOWS = True

DEMAND_WINDOWS = [7, 30]

TARGET_COLUMN = 'actual_new_occupied_rooms'

CANDIDATE_FEATURES = ['day_of_week', 'month', 'is_weekend', 'day_of_year', 'rooms_on_books', 'historical_demand_7d', 'historical_demand_30d', 'historical_adr_30d', 'historical_retention_rate']

PROHIBITED_PREDICTORS = {'invalid_cancellation_indicator_flag', 'checkout_date_mismatch_flag', 'invalid_checkout_date', 'is_canceled', 'is_no_show_reservation', 'eligible_booking_snapshot', 'same_day_booking_flag', 'extreme_lead_time_flag', 'zero_adr_flag', 'eligible_retention_deduplicated', 'assigned_room_type', 'realized_room_nights_proxy', 'actual_occupancy', 'eligible_reference_adr', 'retention_outcome', 'is_completed_stay', 'status_before_booking_flag', 'actual_total_occupied_rooms', 'realized_room_nights_deduplicated', 'missing_guest_count_flag', 'checkout_before_arrival_flag', 'adr', 'actual_revenue', 'eligible_realized_demand', 'eligible_realized_demand_deduplicated', 'invalid_booking_date', 'duplicate_beyond_first_flag', 'outcome_mismatch_flag', 'status_date', 'zero_guest_flag', 'duplicate_candidate', 'eligible_overnight_reservation', 'eligible_reference_adr_deduplicated', 'invalid_adr_flag', 'negative_adr_flag', 'reservation_status', 'eligible_retention_analysis', 'eligible_reference_adr_including_high', 'invalid_guest_count_flag', 'invalid_status_date', 'cancellation_before_booking_flag', 'quality_classification', 'reference_adr_value', 'reservation_status_date', 'missing_adr_flag', 'actual_retained_rooms', 'invalid_stay_duration', 'realized_room_nights_status_scenario', 'invalid_lead_time', 'cancellation_after_arrival_flag', 'is_canceled_reservation', 'high_adr_flag', 'no_show_before_arrival_flag', 'invalid_arrival_date', 'long_lead_time_flag', 'zero_night_stay', 'booking_changes', 'actual_new_occupied_rooms', 'eligible_booking_snapshot_deduplicated', 'large_party_flag', 'long_stay_flag', 'non_completion_event_date', 'invalid_reservation_status_flag', 'extreme_stay_duration_flag', 'days_in_waiting_list'}

PARTITION_ORDER = ['Training', 'Validation', 'Test']

EDA_START = pd.Timestamp('2015-08-27 00:00:00')

EDA_END = pd.Timestamp('2017-08-31 00:00:00')

def evaluate_historical_demand_window(

    history,

    decision_date,

    window_days,

    lag_days=0

):

    if (

        isinstance(window_days, (bool, np.bool_))

        or not isinstance(
            window_days, (int, np.integer)
        )

        or window_days <= 0

    ):

        raise ValueError(
            "Window length must be a positive integer."
        )


    if (

        isinstance(lag_days, (bool, np.bool_))

        or not isinstance(
            lag_days, (int, np.integer)
        )

        or lag_days < 0

    ):

        raise ValueError(
            "Reporting lag must be a nonnegative integer."
        )


    decision_date = pd.Timestamp(decision_date)

    if pd.isna(decision_date):

        raise ValueError(
            "Decision date must be valid."
        )


    decision_date = decision_date.normalize()


    required_columns = {

        "stay_date",

        "cohort_observed",

        "cohort_outcome_available_date",

        "actual_total_realized_rooms"

    }


    if not required_columns.issubset(history.columns):

        raise ValueError(
            "Required historical columns are missing."
        )


    if history["stay_date"].duplicated().any():

        raise ValueError(
            "Historical stay dates must be unique."
        )


    window_end = (

        decision_date

        - pd.Timedelta(days=int(lag_days))

    )


    window_start = (

        window_end

        - pd.Timedelta(days=int(window_days) - 1)

    )


    expected_dates = pd.date_range(

        window_start,

        window_end,

        freq="D"

    )


    window = (

        history.set_index("stay_date")

        .reindex(expected_dates)

    )


    observed = window["cohort_observed"].eq(True)


    mature = (

        observed

        & window[
            "cohort_outcome_available_date"
        ].notna()

        & window[
            "cohort_outcome_available_date"
        ].le(decision_date)

        & window[
            "actual_total_realized_rooms"
        ].notna()

    )


    observed_days = int(observed.sum())

    mature_days = int(mature.sum())


    complete = mature_days == window_days


    if complete:

        status = "Complete"

    elif mature_days > 0:

        status = "Partial"

    else:

        status = "Unavailable"


    mature_only_mean = (

        float(

            window.loc[

                mature,

                "actual_total_realized_rooms"

            ].mean()

        )

        if mature_days > 0

        else np.nan

    )


    return {

        "decision_date": decision_date,

        "window_start": window_start,

        "window_end": window_end,

        "window_days": int(window_days),

        "lag_days": int(lag_days),

        "observed_days": observed_days,

        "mature_days": mature_days,

        "unobserved_days": (
            window_days - observed_days
        ),

        "observed_but_unavailable_days": (
            observed_days - mature_days
        ),

        "maturity_coverage_pct": (
            mature_days / window_days * 100
        ),

        "window_status": status,

        "complete_window_mean": (

            mature_only_mean

            if complete

            else np.nan

        ),

        "diagnostic_mature_only_mean": (
            mature_only_mean
        )

    }


def evaluate_adr_availability(

    adr_source,

    decision_date,

    lookback_days=30

):

    decision_date = pd.Timestamp(
        decision_date
    ).normalize()


    window_start = (

        decision_date

        - pd.Timedelta(days=lookback_days - 1)

    )


    eligible = adr_source.loc[

        adr_source["checkout_date"].between(

            window_start,

            decision_date

        )

        & adr_source[
            "outcome_available_date"
        ].le(decision_date)

    ]


    coverage_supported = (

        window_start >= EDA_START

        and decision_date <= EDA_END

    )


    return {

        "adr_window_start": window_start,

        "adr_window_end": decision_date,

        "adr_coverage_supported": coverage_supported,

        "adr_observations": len(eligible),

        "adr_observed_checkout_dates": (

            eligible["checkout_date"].nunique()

        ),

        "historical_adr_median": (

            float(eligible["reference_adr_value"].median())

            if coverage_supported and not eligible.empty

            else np.nan

        )

    }


def evaluate_retention_availability(

    history,

    decision_date,

    lookback_days=90

):

    decision_date = pd.Timestamp(
        decision_date
    ).normalize()


    window_start = (

        decision_date

        - pd.Timedelta(days=lookback_days - 1)

    )


    window = history.loc[

        history["stay_date"].between(

            window_start,

            decision_date

        )

    ]


    mature = window.loc[

        window["cohort_observed"]

        & window[
            "cohort_outcome_available_date"
        ].le(decision_date)

    ]


    eligible = mature.loc[

        mature["rooms_on_books"].gt(0)

    ]


    booked_rooms = int(
        eligible["rooms_on_books"].sum()
    )


    retained_rooms = int(
        eligible["actual_retained_rooms"].sum()
    )


    sufficient_history = (

        len(eligible) >= MINIMUM_RETENTION_DATES

        and booked_rooms >= MINIMUM_HISTORICAL_BOOKED_ROOMS

    )


    return {

        "retention_window_start": window_start,

        "retention_window_end": decision_date,

        "retention_expected_dates": lookback_days,

        "retention_covered_dates": len(window),

        "retention_mature_dates": len(mature),

        "retention_eligible_dates": len(eligible),

        "retention_maturity_coverage_pct": (

            len(mature) / lookback_days * 100

        ),

        "retention_booked_rooms": booked_rooms,

        "retention_retained_rooms": retained_rooms,

        "retention_sufficient_history": sufficient_history,

        "historical_retention_estimate": (

            retained_rooms / booked_rooms

            if sufficient_history

            else np.nan

        )

    }


def construct_calendar_features(stay_dates):

    dates = pd.Series(

        pd.to_datetime(stay_dates, errors="raise")

    ).reset_index(drop=True)


    if dates.isna().any():

        raise ValueError(
            "Stay dates must not contain missing values."
        )


    dates = dates.dt.normalize()


    return pd.DataFrame({

        "day_of_week":
            dates.dt.dayofweek.astype("int64"),

        "month":
            dates.dt.month.astype("int64"),

        "is_weekend":
            dates.dt.dayofweek.ge(5).astype("int64"),

        "day_of_year":
            dates.dt.dayofyear.astype("int64")

    })


def construct_historical_features(

    decision_date,

    outcome_history,

    adr_source,

    demand_lag_days=45

):

    decision_date = pd.Timestamp(decision_date)

    if pd.isna(decision_date):

        raise ValueError("Invalid decision date.")


    decision_date = decision_date.normalize()


    demand_7d = evaluate_historical_demand_window(

        outcome_history,

        decision_date,

        window_days=7,

        lag_days=demand_lag_days

    )


    demand_30d = evaluate_historical_demand_window(

        outcome_history,

        decision_date,

        window_days=30,

        lag_days=demand_lag_days

    )


    adr_result = evaluate_adr_availability(

        adr_source,

        decision_date,

        lookback_days=ADR_LOOKBACK_DAYS

    )


    retention_result = evaluate_retention_availability(

        outcome_history,

        decision_date,

        lookback_days=RETENTION_LOOKBACK_DAYS

    )


    return {

        # Approved historical predictors.

        "historical_demand_7d":
            demand_7d["complete_window_mean"],

        "historical_demand_30d":
            demand_30d["complete_window_mean"],

        "historical_adr_30d":
            adr_result["historical_adr_median"],

        "historical_retention_rate":
            retention_result["historical_retention_estimate"],


        # Historical demand audit metadata.

        "demand_reporting_lag_days":
            demand_lag_days,

        "demand_7d_window_start":
            demand_7d["window_start"],

        "demand_7d_window_end":
            demand_7d["window_end"],

        "demand_7d_observed_days":
            demand_7d["observed_days"],

        "demand_7d_mature_days":
            demand_7d["mature_days"],

        "demand_7d_status":
            demand_7d["window_status"],

        "demand_30d_window_start":
            demand_30d["window_start"],

        "demand_30d_window_end":
            demand_30d["window_end"],

        "demand_30d_observed_days":
            demand_30d["observed_days"],

        "demand_30d_mature_days":
            demand_30d["mature_days"],

        "demand_30d_status":
            demand_30d["window_status"],


        # Historical ADR audit metadata.

        "adr_window_start":
            adr_result["adr_window_start"],

        "adr_window_end":
            adr_result["adr_window_end"],

        "adr_coverage_supported":
            adr_result["adr_coverage_supported"],

        "adr_observations":
            adr_result["adr_observations"],

        "adr_observed_checkout_dates":
            adr_result["adr_observed_checkout_dates"],


        # Historical retention audit metadata.

        "retention_window_start":
            retention_result["retention_window_start"],

        "retention_window_end":
            retention_result["retention_window_end"],

        "retention_mature_dates":
            retention_result["retention_mature_dates"],

        "retention_eligible_dates":
            retention_result["retention_eligible_dates"],

        "retention_maturity_coverage_pct":
            retention_result["retention_maturity_coverage_pct"],

        "retention_booked_rooms":
            retention_result["retention_booked_rooms"],

        "retention_retained_rooms":
            retention_result["retention_retained_rooms"],

        "retention_sufficient_history":
            retention_result["retention_sufficient_history"]

    }


def construct_feature_dataset(

    candidate_base,

    outcome_history,

    adr_source,

    demand_lag_days=45,

    scenario_name="Primary"

):

    required_base_columns = {

        "stay_date",

        "decision_date",

        "provisional_partition",

        "rooms_on_books"

    }


    if not required_base_columns.issubset(

        candidate_base.columns

    ):

        raise ValueError(
            "Required candidate feature columns are missing."
        )


    if candidate_base.empty:

        raise ValueError(
            "Candidate feature population must not be empty."
        )


    if not isinstance(scenario_name, str) or not scenario_name.strip():

        raise ValueError("Scenario name must not be empty.")


    # Explicit allowlist prevents accidental propagation
    # of retrospective target columns.

    base = candidate_base[

        [

            "stay_date",

            "decision_date",

            "provisional_partition",

            "rooms_on_books"

        ]

    ].copy()


    for column in ["stay_date", "decision_date"]:

        base[column] = pd.to_datetime(

            base[column],

            errors="raise"

        ).dt.normalize()


    if base[["stay_date", "decision_date"]].isna().any().any():

        raise ValueError(
            "Candidate dates must not be missing."
        )


    if base["stay_date"].duplicated().any():

        raise ValueError(
            "Candidate stay dates must be unique."
        )


    if not (

        base["stay_date"] - base["decision_date"]

    ).dt.days.eq(FORECAST_HORIZON).all():

        raise ValueError(
            "Candidate decision horizon is inconsistent."
        )


    rooms = pd.to_numeric(

        base["rooms_on_books"],

        errors="raise"

    )


    if (

        rooms.isna().any()

        or not np.isfinite(rooms).all()

        or rooms.lt(0).any()

        or not rooms.mod(1).eq(0).all()

    ):

        raise ValueError(
            "Rooms on books must be finite nonnegative integers."
        )


    base["rooms_on_books"] = rooms.astype("int64")


    base = base.sort_values(

        "stay_date"

    ).reset_index(drop=True)


    calendar_features = construct_calendar_features(

        base["stay_date"]

    )


    historical_records = []


    for row in base.itertuples(index=False):

        historical_records.append(

            construct_historical_features(

                decision_date=row.decision_date,

                outcome_history=outcome_history,

                adr_source=adr_source,

                demand_lag_days=demand_lag_days

            )

        )


    historical_features = pd.DataFrame(
        historical_records
    )


    features = pd.concat(

        [

            base,

            calendar_features,

            historical_features

        ],

        axis=1

    )


    features.insert(0, "scenario", scenario_name)


    # Basic predictor validity.

    feature_validity = pd.DataFrame({

        "day_of_week":
            features["day_of_week"].between(0, 6),

        "month":
            features["month"].between(1, 12),

        "is_weekend":
            features["is_weekend"].isin([0, 1]),

        "day_of_year":
            features["day_of_year"].between(1, 366),

        "rooms_on_books":
            features["rooms_on_books"].ge(0),

        "historical_demand_7d":
            features["historical_demand_7d"].ge(0),

        "historical_demand_30d":
            features["historical_demand_30d"].ge(0),

        "historical_adr_30d":
            features["historical_adr_30d"].gt(0),

        "historical_retention_rate":
            features["historical_retention_rate"].between(0, 1)

    })


    finite_predictors = pd.DataFrame(

        np.isfinite(

            features[CANDIDATE_FEATURES].to_numpy(
                dtype=float
            )

        ),

        columns=CANDIDATE_FEATURES,

        index=features.index

    )


    feature_validity = (

        feature_validity

        & finite_predictors

        & features[CANDIDATE_FEATURES].notna()

    )


    features["available_feature_count"] = (

        feature_validity.sum(axis=1)

    )


    features["all_features_available"] = (

        feature_validity.all(axis=1)

    )


    features["unavailable_features"] = [

        ", ".join(

            feature

            for feature in CANDIDATE_FEATURES

            if not validity[feature]

        )

        for validity in feature_validity.to_dict(
            orient="records"
        )

    ]


    features["feature_availability_status"] = np.where(

        features["all_features_available"],

        "Complete",

        "Incomplete"

    )


    # Keep identifiers, approved predictors and
    # diagnostic metadata in separate column groups.

    identifier_columns = [

        "scenario",

        "stay_date",

        "decision_date",

        "provisional_partition"

    ]


    metadata_columns = [

        column

        for column in features.columns

        if column not in (

            identifier_columns + CANDIDATE_FEATURES

        )

    ]


    features = features[

        identifier_columns

        + CANDIDATE_FEATURES

        + metadata_columns

    ]


    if TARGET_COLUMN in features.columns:

        raise ValueError(
            "Forecasting target must not enter feature construction."
        )


    return features


def estimate_retained_rooms(rooms_on_books, retention_rate):

    if isinstance(rooms_on_books, (bool, np.bool_)):
        raise ValueError(
            "Rooms on books must be a nonnegative integer."
        )

    if isinstance(retention_rate, (bool, np.bool_)):
        raise ValueError(
            "Retention rate must be a numeric proportion."
        )

    try:

        rooms = float(rooms_on_books)

    except (TypeError, ValueError):

        raise ValueError(
            "Rooms on books must be numeric."
        )

    if (

        not np.isfinite(rooms)

        or rooms < 0

        or not rooms.is_integer()

    ):

        raise ValueError(
            "Rooms on books must be a finite nonnegative integer."
        )

    # Missing historical retention is not treated as zero.

    if pd.isna(retention_rate):

        return np.nan

    try:

        rate = float(retention_rate)

    except (TypeError, ValueError):

        raise ValueError(
            "Retention rate must be numeric."
        )

    if not np.isfinite(rate) or not 0 <= rate <= 1:

        raise ValueError(
            "Retention rate must be between 0 and 1."
        )

    return rooms * rate


def apply_temporal_eligibility(
    dataset,
    initial_fit_cutoff,
    final_refit_cutoff
):

    required_columns = {

        "stay_date",

        "decision_date",

        "provisional_partition",

        "all_features_available",

        "target_valid",

        "target_outcome_available_date"

    }

    if not required_columns.issubset(dataset.columns):

        raise ValueError(
            "Required temporal eligibility columns are missing."
        )

    if dataset.empty:

        raise ValueError(
            "Temporal eligibility dataset must not be empty."
        )

    result = dataset.copy(deep=True)

    initial_cutoff = pd.Timestamp(
        initial_fit_cutoff
    ).normalize()

    final_cutoff = pd.Timestamp(
        final_refit_cutoff
    ).normalize()

    if pd.isna(initial_cutoff) or pd.isna(final_cutoff):

        raise ValueError("Fitting cutoffs must be valid dates.")

    if initial_cutoff >= final_cutoff:

        raise ValueError(
            "Initial fitting cutoff must precede final refitting cutoff."
        )

    for column in [
        "stay_date",
        "decision_date",
        "target_outcome_available_date"
    ]:

        result[column] = pd.to_datetime(
            result[column],
            errors="raise"
        ).dt.normalize()

    if result[
        ["stay_date", "decision_date"]
    ].isna().any().any():

        raise ValueError(
            "Stay dates and decision dates must not be missing."
        )

    if result["stay_date"].duplicated().any():

        raise ValueError("Stay dates must be unique.")

    if not (
        result["stay_date"] - result["decision_date"]
    ).dt.days.eq(FORECAST_HORIZON).all():

        raise ValueError("Inconsistent forecasting horizon.")

    if not result["provisional_partition"].isin(
        ["Training", "Validation", "Test"]
    ).all():

        raise ValueError("Invalid chronological partition.")

    for column in [
        "all_features_available",
        "target_valid"
    ]:

        if (

            result[column].isna().any()

            or not pd.api.types.is_bool_dtype(
                result[column]
            )

        ):

            raise ValueError(
                f"{column} must contain nonmissing Boolean values."
            )

    maturity = result["target_outcome_available_date"]

    if (

        maturity.notna()

        & maturity.lt(result["stay_date"])

    ).any():

        raise ValueError(
            "Outcome availability cannot precede the stay date."
        )

    partition = result["provisional_partition"]

    training = partition.eq("Training")

    validation = partition.eq("Validation")

    test = partition.eq("Test")

    # Check partition consistency with fitting cutoffs.

    if (

        (training & result["decision_date"].ge(initial_cutoff)).any()

        or (
            validation
            & result["decision_date"].lt(initial_cutoff)
        ).any()

        or (
            validation
            & result["decision_date"].ge(final_cutoff)
        ).any()

        or (
            test
            & result["decision_date"].lt(final_cutoff)
        ).any()

    ):

        raise ValueError(
            "Partition dates are inconsistent with fitting cutoffs."
        )

    result["preliminary_model_eligible"] = (

        result["all_features_available"]

        & result["target_valid"]

        & maturity.notna()

    )

    preliminary = result["preliminary_model_eligible"]

    result["outcome_available_at_initial_fit"] = (
        maturity.notna()
        & maturity.le(initial_cutoff)
    )

    result["outcome_available_at_final_refit"] = (
        maturity.notna()
        & maturity.le(final_cutoff)
    )

    # Stage-specific eligibility.

    result["initial_training_eligible"] = (

        training

        & preliminary

        & result["outcome_available_at_initial_fit"]

    )

    result["validation_selection_eligible"] = (

        validation

        & preliminary

        & result["outcome_available_at_final_refit"]

    )

    result["final_refit_eligible"] = (

        (training | validation)

        & preliminary

        & result["outcome_available_at_final_refit"]

    )

    result["test_evaluation_eligible"] = (

        test

        & preliminary

    )

    # Prediction eligibility does not require a future label.

    result["validation_prediction_eligible"] = (

        validation

        & result["all_features_available"]

    )

    result["test_prediction_eligible"] = (

        test

        & result["all_features_available"]

    )

    # Identify observations excluded solely by temporal maturity.

    result["initial_training_temporally_purged"] = (

        training

        & preliminary

        & ~result["outcome_available_at_initial_fit"]

    )

    result["validation_temporally_purged"] = (

        validation

        & preliminary

        & ~result["outcome_available_at_final_refit"]

    )

    result["final_refit_temporally_purged"] = (

        (training | validation)

        & preliminary

        & ~result["outcome_available_at_final_refit"]

    )

    result["training_recovered_for_refit"] = (

        result["initial_training_temporally_purged"]

        & result["final_refit_eligible"]

    )

    # Primary exclusion reason for the original partition role.

    result["partition_eligibility_status"] = np.select(

        [

            ~result["all_features_available"],

            ~result["target_valid"] | maturity.isna(),

            result["initial_training_temporally_purged"],

            result["validation_temporally_purged"]

        ],

        [

            "Incomplete predictors",

            "Invalid or unavailable target",

            "Outcome unavailable at initial fitting cutoff",

            "Outcome unavailable at model selection cutoff"

        ],

        default="Eligible"

    )

    return result


def create_model_stage_dataset(dataset, eligibility_column):

    if eligibility_column not in dataset.columns:

        raise ValueError(
            "Requested eligibility column is unavailable."
        )

    if not pd.api.types.is_bool_dtype(
        dataset[eligibility_column]
    ):

        raise ValueError(
            "Eligibility column must be Boolean."
        )

    selected = (

        dataset.loc[dataset[eligibility_column]]

        .copy()

        .sort_values("stay_date")

        .reset_index(drop=True)

    )

    if selected.empty:

        raise ValueError(
            "Selected modeling population is empty."
        )

    X = selected[CANDIDATE_FEATURES].copy()

    y = selected[TARGET_COLUMN].copy()

    metadata = selected[

        [

            "stay_date",

            "decision_date",

            "provisional_partition",

            "target_outcome_available_date",

            "target_maturity_days"

        ]

    ].copy()

    if X.isna().any().any():

        raise ValueError(
            "Eligible predictor matrix contains missing values."
        )

    if not np.isfinite(
        X.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Eligible predictor matrix contains nonfinite values."
        )

    if (

        y.isna().any()

        or not np.isfinite(y.to_numpy(dtype=float)).all()

        or y.lt(0).any()

        or not y.mod(1).eq(0).all()

    ):

        raise ValueError(
            "Eligible forecasting labels are invalid."
        )

    if TARGET_COLUMN in X.columns:

        raise ValueError(
            "Forecasting target entered the predictor matrix."
        )

    if set(X.columns).intersection(PROHIBITED_PREDICTORS):

        raise ValueError(
            "Prohibited direct predictors entered the matrix."
        )

    assert len(X) == len(y) == len(metadata)

    assert X.index.equals(y.index)

    assert X.index.equals(metadata.index)

    return {

        "data": selected,

        "X": X,

        "y": y,

        "metadata": metadata

    }


def construct_deduplicated_sources(
    snapshot_source,
    adr_source
):

    flag = "duplicate_beyond_first_flag"

    for source in [snapshot_source, adr_source]:

        if flag not in source.columns:

            raise ValueError(
                "Duplicate-handling flag is missing."
            )

        if (
            source[flag].isna().any()
            or not pd.api.types.is_bool_dtype(source[flag])
        ):

            raise ValueError(
                "Duplicate flags must be nonmissing Boolean values."
            )

    dedup_snapshots = snapshot_source.loc[
        ~snapshot_source[flag]
    ].copy(deep=True)

    dedup_adr = adr_source.loc[
        ~adr_source[flag]
    ].copy(deep=True)

    if dedup_snapshots.empty or dedup_adr.empty:

        raise ValueError(
            "Deduplicated historical source is empty."
        )

    return dedup_snapshots, dedup_adr
