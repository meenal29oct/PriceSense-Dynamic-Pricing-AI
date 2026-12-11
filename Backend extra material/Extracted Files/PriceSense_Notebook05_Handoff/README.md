# PriceSense - Dynamic Pricing AI

## Standalone application backend

Schema version: 1.0.0

Hotel scope: City Hotel

Forecast horizon: 30 days.

Selected forecasting model: Random Forest D

## Purpose

PriceSense forecasts additional occupied rooms and
simulates capacity-constrained incremental room revenue
under explicitly assumed price elasticity.

The application supports human pricing decisions.
It does not automatically execute prices.

## Installation

Use Python 3.13.18 and install
the pinned backend requirements:

    python -m pip install -r requirements.txt

The Streamlit frontend and its dependencies will be
added during application development.

## Example

    from pricing_engine import (
        run_pricing_engine,
        PricingAssumptions
    )

    inputs = {
        "stay_date": "2017-05-31",
        "rooms_on_books": 200,
        "historical_demand_7d": 200.0,
        "historical_demand_30d": 190.0,
        "historical_adr_30d": 117.0,
        "historical_retention_rate": 0.85
    }

    assumptions = PricingAssumptions()

    result = run_pricing_engine(
        inputs,
        assumptions
    )

    print(result["kpis"])
    print(result["warnings"])

## Output components

The engine returns validated inputs, assumptions,
forecast demand, inventory, candidate simulations,
recommendations, benchmark comparisons, uncertainty,
warnings, interpretation and application-ready KPIs.

## Validation evidence

Notebook end-to-end stress tests:
341

Historical pricing reconciliation dates:
185

Invalid requests reaching model inference:
0

These results describe notebook testing.
Standalone verification is completed in Section 13.2.

## Business limitations

- Actual hotel capacity has not been independently verified.
- Price elasticity is assumed, not causally estimated.
- Historical ADR is a reference-price proxy.
- Forecast demand is not unconstrained market demand.
- Historical retention is an estimate.
- Forecast scenario coverage is not guaranteed.
- Simulated revenue is not realized financial impact.
- Existing reservations are not repriced.
- Profit optimization is not claimed.
- Under default assumptions, optimized prices equal the
  uniform 20 percent discount benchmark.
- Historical support warnings require human review.

## Security

Load only trusted project model artifacts.
Joblib files must not be accepted from untrusted users.

Checksums detect changes relative to the included manifest.
They do not establish independent publisher authenticity.

## Deployment status

Backend export completed.

Independent runtime verification, Streamlit development,
actual user-interface testing and deployment remain
separate completion requirements.


## Independent standalone verification results

- Notebook integrated stress tests: 341 passed.
- Standalone export checks: 35 passed.
- Independent standalone checks:
  290 passed.
- Historical pricing decisions: 185 verified.
- Original forecasting reference scenarios: 18 verified.
- Invalid requests reaching ML inference: 0.
- Historical support warning dates: 78.
- Average standalone pricing runtime:
  0.3492 seconds.
- P95 standalone pricing runtime:
  0.5976 seconds.

To reproduce standalone verification:

    python verify_application.py

The backend is ready for application development.

Independent verification was performed in a fresh
Python process using the existing installed environment.

A clean-environment installation, Streamlit user-interface
testing and production deployment have not yet been verified.

The default simulated pricing strategy is equivalent to
a uniform 20 percent discount. The estimated revenue uplift
must not be interpreted as incremental AI value relative
to that equivalent discount strategy.
