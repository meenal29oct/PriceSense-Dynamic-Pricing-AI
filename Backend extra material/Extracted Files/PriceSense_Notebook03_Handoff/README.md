# PriceSense Dynamic Pricing AI

## Notebook 03 - Feature Engineering Handoff

### Business Objective

PriceSense supports hotel room pricing decisions
by forecasting additional realized room demand
and evaluating alternative pricing scenarios.

Hotel managers retain final pricing authority.

No room prices are changed automatically.

### Historical Dataset

Source: Hotel Booking Demand dataset.

Hotel population: City Hotel.

Candidate stay dates:
2015-12-25 through
2017-08-31.

Upstream Notebook 02 archive SHA-256:

3df29ade7445e1216a1f953995a10412e6a330e8b68d8f390c00bd412d01d3a4

### Forecasting Methodology

Forecasting horizon: 30 calendar days.

Historical demand reporting lag:
45 calendar days.

Decision cutoff convention:
End of calendar day.

Forecasting target:

actual_new_occupied_rooms

The target represents additional realized room-night
demand from reservations made after the pricing
decision cutoff.

One room per reservation is assumed.

Existing reservations are handled separately using
decision-time historical retention estimates.

The target represents observed realized bookings,
not unconstrained market demand.

### Approved Forecasting Predictors

- day_of_week
- month
- is_weekend
- day_of_year
- rooms_on_books
- historical_demand_7d
- historical_demand_30d
- historical_adr_30d
- historical_retention_rate

Only these nine predictors may enter the approved
forecasting models.

Retrospective targets, outcome availability dates
and other metadata must not enter the predictor matrix.

### Modeling Populations

| Stage | Observations |
|---|---:|
| Initial training | 358 |
| Validation selection | 56 |
| Final refit | 468 |
| Held-out test | 93 |

Initial model fitting cutoff:
2017-01-29.

Model selection cutoff:
2017-05-01.

Final model refitting cutoff:
2017-05-01.

The final refit population overlaps the initial
training and validation populations.

The stage counts must not be added together.

Validation predictions can be generated for 92 dates,
but only 56 mature outcomes are eligible for
model selection.

This exclusion may affect the representativeness
of the validation population.

### Directory Structure

datasets/
    Canonical feature and temporal datasets.
    Historical outcome and ADR sources.
    Candidate feature inputs.
    Matched duplicate sensitivity data.

datasets/primary/
    Primary modeling populations.

datasets/deduplicated/
    Alternative modeling populations.

Each scenario contains:

    initial_train/
    validation_selection/
    final_refit/
    held_out_test/

Each stage contains:

    X.parquet
    y.parquet
    metadata.parquet

The three files preserve identical chronological
row ordering.

Prediction-only populations exclude retrospective
forecasting labels.

reports/
    Analytical diagnostics, business conclusions,
    feature contracts and risk documentation.

reports/validation/
    Original reported validation evidence.

figures/
    Analytical visualizations.

pricesense_utils.py
    Original Notebook 02 reservation utilities.

pricesense_feature_utils.py
    Exported feature engineering and temporal utilities.

notebook03_configuration.json
    Approved downstream modeling configuration.

export_manifest.csv
    Artifact inventory and SHA-256 checksums.

### Notebook 04 Implementation Instructions

1. Verify archive integrity and member checksums.
2. Load notebook03_configuration.json.
3. Preserve the approved predictor order.
4. Load initial training predictors and targets.
5. Fit preprocessing only on eligible fitting data.
6. Construct maturity-aware historical benchmarks.
7. Evaluate Linear Regression and Random Forest.
8. Use eligible validation observations for model
   and hyperparameter selection.
9. Lock the selected model specification.
10. Refit using the approved final refit population.
11. Evaluate held-out test performance only after
    model selection and refitting.
12. Assess duplicate-handling sensitivity.
13. Document predictive performance and limitations.

Historical benchmark calculations must use only
eligible mature outcomes available at each
pricing decision cutoff.

Compare models and benchmarks on identical
eligible evaluation dates.

Report benchmark coverage and any unavailable
benchmark predictions.

Do not silently replace missing benchmark
predictions with zero.

Preliminary Notebook 02 benchmark metrics are
not final comparable model performance estimates.

### Modeling Recommendations

Preserve all nine approved predictors initially.

Investigate multicollinearity and numerical
conditioning for Linear Regression.

Use conservative Random Forest complexity.

Avoid random train-test splitting.

Fit any preprocessing only on eligible fitting data.

Document the treatment of negative predictions.

Apply a consistent nonnegative prediction policy
when evaluating the competing forecasting methods.

Do not revise the primary model based on
held-out test performance.

### Duplicate Sensitivity

The primary scenario preserves potential
duplicate reservation records.

The alternative scenario excludes records flagged
as duplicates beyond the first occurrence.

Neither scenario represents independently
verified reservation-level ground truth.

Both scenarios preserve identical eligible
modeling dates.

The alternative scenario is a robustness assessment,
not a replacement for the primary scenario.

### Pricing Simulation Requirements

Notebook 05 will combine incremental demand
forecasts with estimated retained reservations.

Hotel capacity and reference rates must be
provided or explicitly assumed.

Price elasticity is an assumption-based
simulation parameter.

The forecasting model does not estimate
causal customer price responses.

Treating forecast demand as baseline demand
at a selected reference rate is an explicit
simulation assumption.

Pricing recommendations must be evaluated
across plausible elasticity scenarios.

### Important Limitations

- Historical reservation snapshots are reconstructed.
- Operational information availability is unverified.
- Actual hotel inventory is unavailable.
- Potential duplicate identities cannot be verified.
- Observed realized bookings are not unconstrained demand.
- Historical ADR does not identify causal price responses.
- Historical ADR may not represent the original offered rate.
- Validation exclusions may affect representativeness.
- Daily observations may exhibit temporal dependence.
- Historical data does not establish current-market validity.
- Reference-rate alignment remains a simulation assumption.
- Price elasticity must be explicitly assumed.

### Validation Evidence

Reported feature engineering checks:
443.

These counts include overlapping implementation
consistency checks and are not independent
statistical experiments.

Standalone utility checks:
23.

Documented risks:
17.

### Readiness

Feature engineering technical validation: complete.

Machine learning training: not started.

Predictive performance: not evaluated.

Pricing simulation: pending.

Application readiness: not established.

Production readiness: not established.

Clean runtime execution must be verified
before the notebook is formally locked.
