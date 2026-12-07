                st.caption(
                    "At elasticity −1.0, when available rooms cover demand across tested rates, "
                    "multiple rates can tie on simulated revenue."
                )
            if default_elasticity_boundary_applies(k, rec, analyzed_elasticity):
                st.caption(
                    "Under default elasticity (−1.50) and nonbinding inventory, optimization coincides with a "
                    "uniform boundary rate. Simulated uplift does not establish causal AI lift."
                )
            else:
                st.caption(
                    "Simulated revenue comparisons assume user-specified price elasticity and do not establish causal AI lift."
                )

    with tab_scen:
        cov_pct = display_value(k.get("historical_empirical_coverage_pct"))
        cov_display = f"{cov_pct:.2f}%" if cov_pct is not None else "78.49%"

        st.markdown(
            f"**80% Empirical Prediction Interval (Historical Empirical Coverage: {cov_display})**\n\n"
            "The interval below reflects the 10th-to-90th percentile empirical residual range calibrated on development "
            "historical data and evaluated on held-out stays (achieving **78.49%** historical coverage, slightly below the nominal 80% target). "
            "If realized demand lands near the lower bound after a rate increase, simulated revenue may fall below the baseline projection (potential downside risk)."
        )

        s1, s2, s3 = st.columns(3)
        s1.metric("Lower Demand Bound", f"{whole_rooms_floor(k['lower_demand'])} rooms")
        s2.metric("Baseline Forecast", f"{whole_rooms_floor(k['baseline_demand'])} rooms")
        s3.metric("Upper Demand Bound", f"{whole_rooms_floor(k['upper_demand'])} rooms")

        if (
            "scenario_evaluations" in result
            and isinstance(result["scenario_evaluations"], pd.DataFrame)
            and not result["scenario_evaluations"].empty
        ):
            st.markdown("**Scenario Demand Sensitivity**")
            st.dataframe(
                friendly_table(result["scenario_evaluations"]),
                hide_index=True,
                use_container_width=True,
            )

        render_training_ranges(result, user_inputs)

        if st.session_state.run_history:
            st.markdown("**Session Input & Run History**")
            history_df = pd.DataFrame(st.session_state.run_history).iloc[::-1]
            st.dataframe(history_df, hide_index=True, use_container_width=True)

    with tab_gov:
        metadata = load_model_metadata() or {}
        model_label = metadata.get("model_name", "Random Forest D")
        mae_val = metadata.get("heldout_mae", 8.15)
        cov_pct = display_value(k.get("historical_empirical_coverage_pct"))
        cov_display = f"{cov_pct:.2f}%" if cov_pct is not None else "78.49%"

        g1, g2, g3 = st.columns(3)
        g1.metric("Forecasting Model", str(model_label))
        g2.metric("Held-Out MAE", f"{float(mae_val):.2f} rooms")
        g3.metric("Historical Coverage", cov_display)
        st.markdown(
            "- **Assumed Price Elasticity:** Price elasticity is user-specified rather than causally estimated from historical price experiments.\n"
            "- **Simulated Revenue Gains:** Projected revenue changes are model-based simulations under assumed elasticity, not guaranteed financial outcomes.\n"
            "- **Hypothetical Future Scenarios:** Evaluations for future stay dates represent hypothetical what-if scenarios calibrated on historical City Hotel data at the 30-day advance cutoff.\n"
            "- **Strategy Ties:** Under unit elasticity or boundary-binding policies, optimization may tie simple rule-based or boundary pricing strategies.\n"
            "- **Human-in-the-Loop Approval Required:** PriceSense is a decision-support prototype and does not automatically publish rates to a PMS or CRS; human review and approval are mandatory."
        )

else:
    if not st.session_state.simple_error and not inputs_changed:
        st.info(
            "Enter your current booking details in the sidebar, "
            "then click **Analyze & Optimize** to generate a pricing recommendation."
        )

# ------------------------------------------------------------
# Collapsed About Section at the Bottom of the Page
# ------------------------------------------------------------
with st.expander("About PriceSense", expanded=False):
    st.markdown(
        "**PriceSense** is an AI-powered hotel revenue management decision-support prototype "
        "developed at **Carnegie Mellon University's Tepper School of Business**. It helps "
        "revenue managers evaluate room pricing decisions at the **30-day advance booking cutoff** "
        "by combining machine learning demand forecasting with constrained price-response optimization."
    )

    a1, a2 = st.columns(2, gap="medium")
    with a1:
        st.markdown("**How It Works**")
        st.markdown(
            "- **1. Demand Forecasting:** Predicts remaining incremental room demand and an 80% empirical "
            "prediction interval (78.49% historical coverage) using historical booking pace (7-day and 30-day demand) and calendar signals.\n"
            "- **2. Inventory Accounting:** Adjusts on-the-books reservations by the expected retention rate "
            "to estimate net available room capacity.\n"
            "- **3. Guardrailed Optimization:** Evaluates candidate prices within user-defined minimum and "
            "maximum rate multipliers under an assumed price elasticity to maximize expected incremental revenue."
        )
    with a2:
        st.markdown("**Responsible Use & Operational Boundaries**")
        st.markdown(
            "- **Human Approval Required:** Designed strictly for human-in-the-loop decision support; PriceSense never "
            "pushes rate changes automatically to a Property Management System (PMS) or Central Reservation System (CRS).\n"
            "- **Assumed Elasticity & Simulated Gains:** Price elasticity is user-assumed and revenue uplifts are simulated, "
            "including potential downside if realized demand falls toward the lower prediction bound.\n"
            "- **Hypothetical Future Scenarios & Ties:** Future stay-date analyses are hypothetical scenarios calibrated on City Hotel "
            "historical data, and optimization may tie simple pricing strategies under flat or boundary-constrained response curves."
        )

st.caption("PriceSense | Carnegie Mellon University | Tepper School of Business")
