# PriceSense Forecasting Package

## Purpose

This package contains the approved frozen demand
forecasting model and supporting inference policies.

## Forecasting Scope

- Hotel: City Hotel
- Decision horizon: 30 days
- Output: Additional occupied rooms

## Required Inference Sequence

1. Construct predictors using decision-time information.
2. Derive calendar predictors from the intended stay date.
3. Validate the predictor DataFrame.
4. Assess historical predictor support.
5. Generate raw model predictions.
6. Apply the nonnegative prediction policy.
7. Apply the approved forecast uncertainty adjustments.
8. Present review warnings and documented limitations.

## Governance

Do not retrain the model during pricing simulation.

Do not modify the approved predictor schema.

Do not interpret historical ADR as the proposed
future room selling price.

Do not interpret feature importance as causal evidence.

Hotel capacity, retained reservations, elasticity
assumptions and revenue optimization must be handled
by the downstream pricing simulation.

Only load trusted serialized model artifacts.

Notebook-level forecasting validation does not
establish production deployment readiness.

Standalone artifact verification completed successfully.
Use the SHA-256 manifest to verify package integrity before loading the model.

## Forecasting Policy Functions

The exported forecasting_policies.py module provides:

- validate_predictor_frame
- assess_predictor_support
- apply_nonnegative_prediction_policy
- construct_demand_scenarios

The model and policies are verified for Notebook 05
integration, not production deployment.

The uncertainty scenarios are empirical adjustments,
not guaranteed statistical prediction intervals.

Historical temporal robustness and duplicate-treatment
sensitivity remain documented limitations.
