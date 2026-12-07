# 🏨 PriceSense | Hotel Revenue Intelligence

**PriceSense** is a machine learning-powered hotel revenue management prototype developed as a student course project at **Carnegie Mellon University's Tepper School of Business**. It combines Random Forest demand forecasting with constrained price-response optimization to support nightly room pricing decisions at the **30-day advance booking cutoff**.

## Overview & Key Features

* **30-Day Advance Demand Forecasting:** Predicts remaining incremental room demand and an 80% empirical prediction interval (78.49% historical coverage; 8.15 rooms held-out MAE) using historical booking pace (7-day and 30-day demand), existing reservations, room rates, retention rates, and calendar patterns.

* **Net Inventory Accounting:** Adjusts on-the-books reservations by the user-defined expected retention rate (`100% - cancellation rate`) to calculate net available room capacity.

* **Guardrailed Revenue Optimization:** Evaluates candidate room rates across configurable discount floors, surcharge ceilings, and price steps under an assumed price elasticity to maximize expected incremental revenue.

* **Actionable Manager Rationale:** Generates concise, two-sentence recommendations explaining whether to raise, lower, or hold nightly rates, paired with a Before & After comparison table (rate, whole-room sales, occupancy, and simulated revenue).

* **Interactive Analytics & Risk Governance:**

  * **Pricing & Revenue Insights:** Side-by-side incremental revenue bar chart and candidate price-response curve built with Plotly.

  * **Compare Pricing Strategies:** Benchmarks PriceSense against static reference pricing, occupancy rules, and unconstrained optimization.

  * **Demand & Revenue Risk:** Evaluates lower, baseline, and upper demand bounds, compares user inputs against historical training ranges, and tracks session run history.

## Usage Guide

1. **Enter Booking Details (Left Sidebar):**

   * **Stay Date:** Arrival date (pricing decisions are modeled 30 days prior to arrival).

   * **Rooms Booked & Hotel Capacity:** Current reservations on the books and total physical sellable rooms.

   * **Reference Room Rate (\$):** Historical average nightly rate over the past 30 days.

   * **Expected Retention Rate (%) & Assumed Price Elasticity:** Expected percentage of booked rooms that materialize and guest price sensitivity (e.g., `-1.50`).

2. **Configure Booking Pace & Price Limits (Optional Expander):**

   * Adjust 7-day and 30-day average daily room demand, maximum discount floor (`10%–100%`), maximum surcharge ceiling (`100%–500%`), and price comparison step.

3. **Click `Analyze & Optimize`:**

   * Review the recommended nightly rate, action narrative, KPI metrics, Before & After table, revenue optimization curves, and risk warnings.

## Limitations & Responsible Use

* **Human-in-the-Loop Approval Required:** PriceSense is a decision-support prototype and does **not** automatically publish rates to a Property Management System (PMS) or Central Reservation System (CRS). All recommendations require managerial review.

* **Assumed Price Elasticity:** Price elasticity and retention rates are user-specified assumptions rather than causally estimated from live price experiments; simulated revenue uplifts are not guaranteed.

* **Historical Scope:** Trained on historical hotel booking data from 2015–2017; live competitor rates, local events, and macroeconomic shifts are not included.

* **Boundary Behavior:** Under default pricing assumptions (`-1.50` elasticity and nonbinding inventory), evaluated stay dates can align with boundary discount strategies; recommendations vary dynamically when inventory constraints or assumptions change.

## Data Citation

Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49.

Available on Kaggle: [Hotel Booking Demand Dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand).