
# bayesian_reliability_verification_app_v9_workflow.py
#
# Workflow-focused Bayesian reliability verification app.
#
# Main design choices:
# 0) Define verification question with exactly 3 inputs and 1 output.
# 1) Baseline demonstration shown as a table.
# 2) Prior evidence shown with input table and calculated parameter table side by side.
# 3) Results tab compares product-test-only and Bayesian posterior with table + bar chart + prior/posterior chart.
# 4) Mixed-duration test plan is a separate tab.
# 5) Mixed-duration tab shows resulting demonstrated reliability and "what can be done" to reach the target:
#    - increase all durations
#    - increase sample count
# 6) Summary lets the user store current results and compare different testing plans in the session.

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from scipy.stats import beta as beta_dist
from math import log, ceil


# =============================================================================
# Page setup
# =============================================================================

st.set_page_config(
    page_title="Bayesian Reliability Verification Workflow",
    layout="wide",
)

st.title("Bayesian Reliability Verification Workflow")
st.caption(
    "Success-run baseline, Bayesian prior evidence, posterior result, Weibayes extension, and mixed-duration plan comparison."
)


# =============================================================================
# Helper functions
# =============================================================================

def format_pct(x, digits=2):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{100 * x:.{digits}f}%"


def beta_from_mean_ess(mean, ess):
    mean = float(np.clip(mean, 1e-9, 1 - 1e-9))
    ess = float(max(ess, 1e-9))
    alpha = mean * ess
    beta_param = (1.0 - mean) * ess
    return alpha, beta_param


def posterior_beta(alpha_0, beta_0, successes, failures):
    return alpha_0 + successes, beta_0 + failures


def binomial_lower_bound(successes, failures, confidence):
    successes = int(successes)
    failures = int(failures)

    if successes <= 0:
        return 0.0

    return float(beta_dist.ppf(1.0 - confidence, successes, failures + 1))


def zero_failure_lower_bound(n_equiv, confidence):
    if n_equiv <= 0:
        return np.nan
    return float((1.0 - confidence) ** (1.0 / n_equiv))


def zero_failure_confidence_at_target(n_equiv, r_target):
    if n_equiv <= 0:
        return 0.0
    if r_target <= 0 or r_target >= 1:
        return np.nan
    return float(1.0 - r_target ** n_equiv)


def required_zero_failure_samples(r_target, confidence):
    if r_target <= 0 or r_target >= 1:
        return np.nan
    if confidence <= 0 or confidence >= 1:
        return np.nan
    return int(ceil(log(1.0 - confidence) / log(r_target)))


def required_samples_binomial_search(r_target, confidence, failures, max_n=200000):
    """
    Minimum total sample size n such that:
    BetaPPF(1 - CL, successes, failures + 1) >= R_target

    successes = n - failures
    """

    failures = int(failures)
    start_n = max(failures + 1, 1)

    for n in range(start_n, max_n + 1):
        successes = n - failures
        lower = binomial_lower_bound(successes, failures, confidence)
        if lower >= r_target:
            return n

    return np.nan


def achieved_confidence_search(n, r_target, failures, tol=1e-6):
    """
    Calculates the maximum confidence level such that the product-test-only lower bound
    is still >= R_target for a given n and failures.

    For zero failures, this is:
    CL = 1 - R_target^n

    For failures, it is found by bisection.
    """

    n = int(n)
    failures = int(failures)
    successes = n - failures

    if n <= 0 or successes <= 0 or failures < 0 or failures > n:
        return np.nan

    if failures == 0:
        return zero_failure_confidence_at_target(n, r_target)

    # If even at low confidence the lower bound is below target, return 0.
    low = 1e-9
    high = 0.999999

    if binomial_lower_bound(successes, failures, low) < r_target:
        return 0.0

    for _ in range(80):
        mid = (low + high) / 2.0
        lower_mid = binomial_lower_bound(successes, failures, mid)

        if lower_mid >= r_target:
            low = mid
        else:
            high = mid

        if high - low < tol:
            break

    return float(low)


def safe_beta_pdf(x, alpha, beta_param):
    y = beta_dist.pdf(x, alpha, beta_param)
    y = np.where(np.isfinite(y), y, np.nan)
    return y


def beta_fit_from_samples(samples):
    mean = float(np.mean(samples))
    variance = float(np.var(samples))

    mean = float(np.clip(mean, 1e-9, 1.0 - 1e-9))
    max_variance = mean * (1.0 - mean)
    variance = float(np.clip(variance, 1e-15, max_variance * 0.999999))

    kappa = mean * (1.0 - mean) / variance - 1.0
    alpha = mean * kappa
    beta_param = (1.0 - mean) * kappa

    return mean, variance, alpha, beta_param, kappa


def weibayes_plan_to_equivalent_exposure(df_plan, target_life, weibull_beta):
    df = df_plan.copy()

    df["duration_ratio"] = df["test_duration"] / target_life
    df["equivalent_exposure_per_sample"] = df["duration_ratio"] ** weibull_beta
    df["total_equivalent_exposure"] = (
        df["number_of_samples"] * df["equivalent_exposure_per_sample"]
    )

    total_equivalent_exposure = float(df["total_equivalent_exposure"].sum())

    return df, total_equivalent_exposure


def make_component_beta_chart(df_components):
    x_min = max(0.001, float(df_components["supported_reliability"].min()) - 0.20)
    x_max = min(0.999, float(df_components["supported_reliability"].max()) + 0.10)

    if x_max <= x_min:
        x_min = 0.001
        x_max = 0.999

    x = np.linspace(x_min, x_max, 1000)

    fig = go.Figure()

    for _, row in df_components.iterrows():
        y = safe_beta_pdf(x, row["alpha"], row["beta"])
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=f"{row['component']} | R={row['supported_reliability']:.3f}, ESS={row['ESS']:.1f}",
            )
        )

    fig.update_layout(
        title="Component Beta priors",
        xaxis_title="Component reliability",
        yaxis_title="Density",
        height=520,
        legend_title="Component prior",
    )

    return fig


def make_product_prior_chart(product_prior_samples, alpha_prior, beta_prior, r_reference):
    x_min = max(0.001, float(np.quantile(product_prior_samples, 0.001)))
    x_max = min(0.999, float(np.quantile(product_prior_samples, 0.999)))

    if x_max <= x_min:
        x_min = 0.001
        x_max = 0.999

    x = np.linspace(x_min, x_max, 1000)

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=product_prior_samples,
            nbinsx=60,
            histnorm="probability density",
            name="Monte Carlo product prior",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=safe_beta_pdf(x, alpha_prior, beta_prior),
            mode="lines",
            name="Fitted product Beta prior",
        )
    )

    fig.add_vline(
        x=float(np.mean(product_prior_samples)),
        line_dash="dash",
        annotation_text="Prior mean",
        annotation_position="top left",
    )

    fig.add_vline(
        x=r_reference,
        line_dash="dot",
        annotation_text="Reference target",
        annotation_position="bottom left",
    )

    fig.update_layout(
        title="Propagated product prior",
        xaxis_title="Product reliability",
        yaxis_title="Density",
        height=520,
        legend_title="Product prior",
    )

    return fig


def make_prior_posterior_chart(
    alpha_prior,
    beta_prior,
    alpha_post,
    beta_post,
    r_reference,
    confidence_reference,
):
    x_candidates = [
        float(beta_dist.ppf(0.001, alpha_prior, beta_prior)),
        float(beta_dist.ppf(0.999, alpha_prior, beta_prior)),
        float(beta_dist.ppf(0.001, alpha_post, beta_post)),
        float(beta_dist.ppf(0.999, alpha_post, beta_post)),
        r_reference,
    ]

    x_low = max(0.001, min(x_candidates) - 0.01)
    x_high = min(0.999, max(x_candidates) + 0.01)

    if x_high <= x_low:
        x_low = 0.001
        x_high = 0.999

    x = np.linspace(x_low, x_high, 1000)

    posterior_mean = alpha_post / (alpha_post + beta_post)
    posterior_lower = float(
        beta_dist.ppf(
            1.0 - confidence_reference,
            alpha_post,
            beta_post,
        )
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x,
            y=safe_beta_pdf(x, alpha_prior, beta_prior),
            mode="lines",
            name="Product prior",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=safe_beta_pdf(x, alpha_post, beta_post),
            mode="lines",
            name="Bayesian posterior",
        )
    )

    fig.add_vline(
        x=r_reference,
        line_dash="dash",
        annotation_text="Reference reliability",
        annotation_position="top left",
    )

    fig.add_vline(
        x=posterior_mean,
        line_dash="dash",
        annotation_text="Posterior mean",
        annotation_position="top right",
    )

    fig.add_vline(
        x=posterior_lower,
        line_dash="dot",
        annotation_text="Posterior lower bound",
        annotation_position="bottom left",
    )

    fig.update_layout(
        title="Product prior and Bayesian posterior",
        xaxis_title="Product reliability",
        yaxis_title="Density",
        height=520,
        legend_title="Distribution",
    )

    return fig


def build_plan_summary_row(
    plan_name,
    plan_type,
    n_physical,
    n_equiv,
    r_target,
    confidence,
    test_only_lower,
    confidence_at_target,
    posterior_mean,
    posterior_lower,
    posterior_conf_at_target,
):
    return {
        "Plan name": plan_name,
        "Plan type": plan_type,
        "Physical samples": n_physical,
        "Equivalent tests": n_equiv,
        "Reliability target": r_target,
        "Confidence target": confidence,
        "Test-only lower bound": test_only_lower,
        "Test-only confidence at target": confidence_at_target,
        "Bayesian posterior mean": posterior_mean,
        "Bayesian lower bound": posterior_lower,
        "Bayesian confidence at target": posterior_conf_at_target,
    }


# =============================================================================
# Session state for stored plans
# =============================================================================

if "stored_plans" not in st.session_state:
    st.session_state["stored_plans"] = []


# =============================================================================
# 0. Define verification question
# =============================================================================

st.header("0. Define Verification Question")

st.markdown(
    """
The success-run definition uses **three inputs** and calculates the **fourth value**.

Choose what you want to calculate.
"""
)

calculation_mode = st.radio(
    "What do you want the success-run tool to calculate?",
    options=[
        "Calculate required sample size n",
        "Calculate demonstrated reliability R",
        "Calculate achieved confidence C",
    ],
    horizontal=True,
    key="calculation_mode",
)

col_q1, col_q2 = st.columns(2)

with col_q1:
    st.subheader("Success-run inputs")

    if calculation_mode == "Calculate required sample size n":
        current_r_target = st.number_input(
            "Input 1: Reliability target R",
            min_value=0.001,
            max_value=0.999999,
            value=0.90,
            step=0.01,
            format="%.5f",
            key="input_r_for_n",
        )

        current_confidence = st.number_input(
            "Input 2: Confidence level C",
            min_value=0.50,
            max_value=0.999,
            value=0.90,
            step=0.01,
            format="%.3f",
            key="input_c_for_n",
        )

        n_failures = st.number_input(
            "Input 3: Failures",
            min_value=0,
            max_value=100,
            value=0,
            step=1,
            key="input_f_for_n",
        )

        n_tested_calc = required_samples_binomial_search(
            current_r_target,
            current_confidence,
            n_failures,
        )

        n_tested = int(n_tested_calc) if np.isfinite(n_tested_calc) else 0
        n_successes = int(n_tested - n_failures) if n_tested >= n_failures else 0

        calculated_output_label = "Calculated output: required sample size n"
        calculated_output_value = n_tested_calc
        calculated_output_display = f"{n_tested_calc:.0f}" if np.isfinite(n_tested_calc) else "n/a"

    elif calculation_mode == "Calculate demonstrated reliability R":
        n_tested = st.number_input(
            "Input 1: Number of tested products n",
            min_value=0,
            max_value=200000,
            value=22,
            step=1,
            key="input_n_for_r",
        )

        current_confidence = st.number_input(
            "Input 2: Confidence level C",
            min_value=0.50,
            max_value=0.999,
            value=0.90,
            step=0.01,
            format="%.3f",
            key="input_c_for_r",
        )

        n_failures = st.number_input(
            "Input 3: Failures",
            min_value=0,
            max_value=int(n_tested),
            value=0,
            step=1,
            key="input_f_for_r",
        )

        n_successes = int(n_tested - n_failures)

        current_r_target = binomial_lower_bound(
            n_successes,
            n_failures,
            current_confidence,
        )

        calculated_output_label = "Calculated output: demonstrated reliability R"
        calculated_output_value = current_r_target
        calculated_output_display = format_pct(current_r_target, 4)

    else:
        n_tested = st.number_input(
            "Input 1: Number of tested products n",
            min_value=0,
            max_value=200000,
            value=22,
            step=1,
            key="input_n_for_c",
        )

        current_r_target = st.number_input(
            "Input 2: Reliability target R",
            min_value=0.001,
            max_value=0.999999,
            value=0.90,
            step=0.01,
            format="%.5f",
            key="input_r_for_c",
        )

        n_failures = st.number_input(
            "Input 3: Failures",
            min_value=0,
            max_value=int(n_tested),
            value=0,
            step=1,
            key="input_f_for_c",
        )

        n_successes = int(n_tested - n_failures)

        current_confidence = achieved_confidence_search(
            n_tested,
            current_r_target,
            n_failures,
        )

        calculated_output_label = "Calculated output: achieved confidence C"
        calculated_output_value = current_confidence
        calculated_output_display = format_pct(current_confidence, 4)

    st.metric(calculated_output_label, calculated_output_display)

with col_q2:
    st.subheader("Improvement objective")

    improvement_goal = st.radio(
        "What do you want to increase?",
        options=[
            "Increase reliability",
            "Increase confidence",
            "Increase both reliability and confidence",
        ],
        index=1,
        key="improvement_goal",
    )

    if improvement_goal in [
        "Increase reliability",
        "Increase both reliability and confidence",
    ]:
        desired_r_target = st.number_input(
            "Desired reliability target",
            min_value=0.001,
            max_value=0.999999,
            value=max(0.95, current_r_target),
            step=0.01,
            format="%.5f",
            key="desired_r_target",
        )
    else:
        desired_r_target = current_r_target

    if improvement_goal in [
        "Increase confidence",
        "Increase both reliability and confidence",
    ]:
        desired_confidence = st.number_input(
            "Desired confidence / credibility level",
            min_value=0.50,
            max_value=0.999,
            value=max(0.95, current_confidence),
            step=0.01,
            format="%.3f",
            key="desired_confidence",
        )
    else:
        desired_confidence = current_confidence

    use_weibayes = st.checkbox(
        "Show the effect of extending test duration using Weibayes",
        value=False,
        key="use_weibayes",
    )

    use_mixed_duration = st.checkbox(
        "Create a mixed-duration test plan",
        value=False,
        key="use_mixed_duration",
    )

if use_mixed_duration:
    use_weibayes = True

st.info(
    f"Current success-run definition: n = {n_tested}, failures = {n_failures}, "
    f"R = {format_pct(current_r_target, 2)}, C = {format_pct(current_confidence, 2)}. "
    f"Selected objective: {improvement_goal}."
)


# =============================================================================
# Common product-test-only baseline calculations
# =============================================================================

product_test_only_lower_current_conf = binomial_lower_bound(
    n_successes,
    n_failures,
    current_confidence,
)

product_test_only_lower_desired_conf = binomial_lower_bound(
    n_successes,
    n_failures,
    desired_confidence,
)

if n_failures == 0:
    product_test_only_conf_at_current_r = zero_failure_confidence_at_target(
        n_tested,
        current_r_target,
    )
    product_test_only_conf_at_desired_r = zero_failure_confidence_at_target(
        n_tested,
        desired_r_target,
    )
    required_n_current_claim = required_zero_failure_samples(
        current_r_target,
        current_confidence,
    )
    required_n_desired_conf = required_zero_failure_samples(
        current_r_target,
        desired_confidence,
    )
    required_n_desired_both = required_zero_failure_samples(
        desired_r_target,
        desired_confidence,
    )
else:
    product_test_only_conf_at_current_r = achieved_confidence_search(
        n_tested,
        current_r_target,
        n_failures,
    )
    product_test_only_conf_at_desired_r = achieved_confidence_search(
        n_tested,
        desired_r_target,
        n_failures,
    )
    required_n_current_claim = required_samples_binomial_search(
        current_r_target,
        current_confidence,
        n_failures,
    )
    required_n_desired_conf = required_samples_binomial_search(
        current_r_target,
        desired_confidence,
        n_failures,
    )
    required_n_desired_both = required_samples_binomial_search(
        desired_r_target,
        desired_confidence,
        n_failures,
    )


# =============================================================================
# Tabs
# =============================================================================

tab_names = [
    "1. Baseline demonstration",
    "2. Prior evidence",
    "3. Results",
]

if use_weibayes:
    tab_names.append("4. Weibayes duration extension")

if use_mixed_duration:
    tab_names.append("5. Mixed duration test plan")

tab_names.append("6. What-if analysis")
tab_names.append("7. Summary & plan comparison")

tabs = st.tabs(tab_names)
tab = dict(zip(tab_names, tabs))


# =============================================================================
# 1. Baseline demonstration
# =============================================================================

with tab["1. Baseline demonstration"]:
    st.header("1. Baseline Demonstration")

    baseline_rows = [
        ("Calculation mode", calculation_mode),
        ("Calculated output", f"{calculated_output_label}: {calculated_output_display}"),
        ("Reliability target R", format_pct(current_r_target, 4)),
        ("Confidence C", format_pct(current_confidence, 4)),
        ("Tested products n", f"{n_tested:.0f}"),
        ("Successes", f"{n_successes:.0f}"),
        ("Failures", f"{n_failures:.0f}"),
        (f"Product-test-only lower bound at C{100 * current_confidence:.1f}", format_pct(product_test_only_lower_current_conf, 4)),
        (f"Product-test-only confidence at R{100 * current_r_target:.1f}", format_pct(product_test_only_conf_at_current_r, 4)),
        ("Required samples for current claim", f"{required_n_current_claim:.0f}" if np.isfinite(required_n_current_claim) else "n/a"),
    ]

    baseline_df = pd.DataFrame(
        baseline_rows,
        columns=["Item", "Result"],
    )

    st.dataframe(
        baseline_df,
        use_container_width=True,
    )

    with st.expander("Baseline interpretation", expanded=False):
        st.markdown(
            """
This tab uses only product-level success-run evidence.

Word-friendly equations:

`R_L,test = BetaPPF(1 - CL, successes, failures + 1)`

For zero failures:

`R_L,test = (1 - CL)^(1/n)`

At fixed reliability target and zero failures:

`CL_test = 1 - R_target^n`
"""
        )

        st.info(
            f"The current success-run definition corresponds to n = {n_tested}, "
            f"failures = {n_failures}, demonstrated reliability {format_pct(current_r_target, 2)}, "
            f"and confidence {format_pct(current_confidence, 2)}."
        )

        if improvement_goal == "Increase confidence":
            missing_equiv = max(0, required_n_desired_conf - n_tested)
            st.warning(
                f"To reach R{100 * current_r_target:.1f}/C{100 * desired_confidence:.1f} classically, "
                f"you would need {required_n_desired_conf} samples with {n_failures} failure(s). "
                f"The current sample size is {n_tested}, so the gap is about {missing_equiv:.0f} samples."
            )

        elif improvement_goal == "Increase both reliability and confidence":
            missing_equiv = max(0, required_n_desired_both - n_tested)
            st.warning(
                f"To reach R{100 * desired_r_target:.1f}/C{100 * desired_confidence:.1f} classically, "
                f"you would need {required_n_desired_both} samples with {n_failures} failure(s). "
                f"The current sample size is {n_tested}, so the gap is about {missing_equiv:.0f} samples."
            )


# =============================================================================
# 2. Prior evidence
# =============================================================================

with tab["2. Prior evidence"]:
    st.header("2. Prior Evidence")

    with st.expander("Description: how prior evidence is used", expanded=False):
        st.markdown(
            """
The Bayesian prior represents evidence available before the product-level test.

For each component, enter:

- supported reliability;
- ESS, the equivalent sample size of the evidence.

The Beta prior is:

`R_j ~ Beta(alpha_j, beta_j)`

with:

`alpha_j = R_supported,j * ESS_j`

`beta_j = (1 - R_supported,j) * ESS_j`

For a series product model:

`R_product = R_1 * R_2 * ... * R_k`

The supported reliability controls where the Beta curve is centered.
The ESS controls how narrow or strong the curve is.
"""
        )

    prior_model = st.radio(
        "How do you want to define the prior?",
        options=[
            "Component prior model",
            "Manual product prior",
        ],
        index=0,
        horizontal=True,
        key="prior_model",
    )

    mc_samples = st.selectbox(
        "Monte Carlo samples for component-to-product prior propagation",
        options=[10_000, 25_000, 50_000, 100_000],
        index=1,
        key="mc_samples",
    )

    if prior_model == "Manual product prior":
        col_manual_1, col_manual_2 = st.columns(2)

        with col_manual_1:
            product_prior_mean = st.number_input(
                "Product prior reliability",
                min_value=0.001,
                max_value=0.999999,
                value=0.90,
                step=0.01,
                format="%.5f",
                key="manual_product_prior_mean",
            )

        with col_manual_2:
            product_prior_ess = st.number_input(
                "Product prior ESS",
                min_value=0.1,
                max_value=10000.0,
                value=10.0,
                step=1.0,
                format="%.2f",
                key="manual_product_prior_ess",
            )

        alpha_prior, beta_prior = beta_from_mean_ess(
            product_prior_mean,
            product_prior_ess,
        )

        rng = np.random.default_rng(42)
        product_prior_samples = rng.beta(
            alpha_prior,
            beta_prior,
            size=int(mc_samples),
        )

        manual_prior_df = pd.DataFrame(
            [
                ("Product prior reliability", format_pct(product_prior_mean, 4)),
                ("Product prior ESS", f"{product_prior_ess:.3f}"),
                ("Alpha prior", f"{alpha_prior:.6f}"),
                ("Beta prior", f"{beta_prior:.6f}"),
            ],
            columns=["Item", "Result"],
        )

        st.dataframe(manual_prior_df, use_container_width=True)

        st.plotly_chart(
            make_product_prior_chart(
                product_prior_samples,
                alpha_prior,
                beta_prior,
                current_r_target,
            ),
            use_container_width=True,
        )

    else:
        default_components = pd.DataFrame(
            {
                "include": [True, True, True, True, True],
                "component": [
                    "Frame assembly",
                    "Wheel set",
                    "Drive train",
                    "Braking system",
                    "Handlebar assembly",
                ],
                "supported_reliability": [0.85, 0.70, 0.90, 0.81, 0.75],
                "ESS": [90.0, 20.0, 35.0, 2.0, 5.0],
                "source / comment": [
                    "Representative component test",
                    "Supplier data",
                    "Previous similar design",
                    "Engineering judgement",
                    "Literature",
                ],
            }
        )

        df_components_input = st.data_editor(
            default_components,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "include": st.column_config.CheckboxColumn("Include"),
                "component": st.column_config.TextColumn("Component"),
                "supported_reliability": st.column_config.NumberColumn(
                    "Supported reliability",
                    min_value=0.001,
                    max_value=0.999999,
                    step=0.001,
                    format="%.5f",
                ),
                "ESS": st.column_config.NumberColumn(
                    "ESS",
                    min_value=0.1,
                    max_value=10000.0,
                    step=1.0,
                    format="%.2f",
                ),
                "source / comment": st.column_config.TextColumn("Source / comment"),
            },
            key="component_prior_editor",
        )

        df_components = df_components_input[
            df_components_input["include"] == True
        ].copy()

        df_components["supported_reliability"] = pd.to_numeric(
            df_components["supported_reliability"],
            errors="coerce",
        )

        df_components["ESS"] = pd.to_numeric(
            df_components["ESS"],
            errors="coerce",
        )

        df_components = df_components.dropna(
            subset=["component", "supported_reliability", "ESS"]
        )

        df_components = df_components[
            (df_components["supported_reliability"] > 0)
            & (df_components["supported_reliability"] < 1)
            & (df_components["ESS"] > 0)
        ].copy()

        if len(df_components) == 0:
            st.error("At least one valid component must be included.")
            st.stop()

        df_components["alpha"] = (
            df_components["supported_reliability"]
            * df_components["ESS"]
        )

        df_components["beta"] = (
            (1.0 - df_components["supported_reliability"])
            * df_components["ESS"]
        )

        rng = np.random.default_rng(42)
        component_samples = []

        for _, row in df_components.iterrows():
            component_samples.append(
                rng.beta(
                    row["alpha"],
                    row["beta"],
                    size=int(mc_samples),
                )
            )

        component_samples = np.vstack(component_samples)
        product_prior_samples = np.prod(component_samples, axis=0)

        (
            product_prior_mean,
            product_prior_variance,
            alpha_product_fit,
            beta_product_fit,
            product_ess_raw,
        ) = beta_fit_from_samples(product_prior_samples)

        product_prior_ess_cap = st.number_input(
            "Maximum product-level ESS used",
            min_value=1.0,
            max_value=10000.0,
            value=100.0,
            step=10.0,
            key="product_prior_ess_cap",
        )

        product_prior_ess = min(product_ess_raw, product_prior_ess_cap)

        alpha_prior, beta_prior = beta_from_mean_ess(
            product_prior_mean,
            product_prior_ess,
        )

        col_table_1, col_table_2 = st.columns(2)

        with col_table_1:
            st.subheader("Prior input table")

            st.dataframe(
                df_components[
                    [
                        "component",
                        "supported_reliability",
                        "ESS",
                        "source / comment",
                    ]
                ].style.format(
                    {
                        "supported_reliability": "{:.5f}",
                        "ESS": "{:.2f}",
                    }
                ),
                use_container_width=True,
            )

        with col_table_2:
            st.subheader("Calculated Beta parameters")

            df_beta_params = df_components[
                [
                    "component",
                    "alpha",
                    "beta",
                ]
            ].copy()

            product_row = pd.DataFrame(
                [
                    {
                        "component": "PRODUCT PRIOR",
                        "alpha": alpha_prior,
                        "beta": beta_prior,
                    }
                ]
            )

            df_beta_params = pd.concat(
                [df_beta_params, product_row],
                ignore_index=True,
            )

            st.dataframe(
                df_beta_params.style.format(
                    {
                        "alpha": "{:.5f}",
                        "beta": "{:.5f}",
                    }
                ),
                use_container_width=True,
            )

        col_chart_1, col_chart_2 = st.columns(2)

        with col_chart_1:
            st.plotly_chart(
                make_component_beta_chart(df_components),
                use_container_width=True,
            )

        with col_chart_2:
            st.plotly_chart(
                make_product_prior_chart(
                    product_prior_samples,
                    alpha_prior,
                    beta_prior,
                    current_r_target,
                ),
                use_container_width=True,
            )

        product_prior_summary_df = pd.DataFrame(
            [
                ("Product prior mean", format_pct(product_prior_mean, 4)),
                ("Raw fitted product ESS", f"{product_ess_raw:.3f}"),
                ("Product ESS used", f"{product_prior_ess:.3f}"),
                ("Product prior alpha", f"{alpha_prior:.6f}"),
                ("Product prior beta", f"{beta_prior:.6f}"),
            ],
            columns=["Item", "Result"],
        )

        st.subheader("Product prior summary")
        st.dataframe(product_prior_summary_df, use_container_width=True)

        st.warning(
            "The product prior uses a series model. If a component prior is conservative, "
            "the product prior can become very conservative. Interpret the product prior as "
            "the reliability supported by the entered evidence, not necessarily the true reliability."
        )


# =============================================================================
# Derived Bayesian posterior from product test
# =============================================================================

alpha_post, beta_post = posterior_beta(
    alpha_prior,
    beta_prior,
    n_successes,
    n_failures,
)

posterior_mean = alpha_post / (alpha_post + beta_post)

posterior_lower_current_conf = float(
    beta_dist.ppf(
        1.0 - current_confidence,
        alpha_post,
        beta_post,
    )
)

posterior_lower_desired_conf = float(
    beta_dist.ppf(
        1.0 - desired_confidence,
        alpha_post,
        beta_post,
    )
)

bayesian_confidence_at_current_r = float(
    1.0 - beta_dist.cdf(
        current_r_target,
        alpha_post,
        beta_post,
    )
)

bayesian_confidence_at_desired_r = float(
    1.0 - beta_dist.cdf(
        desired_r_target,
        alpha_post,
        beta_post,
    )
)


# =============================================================================
# 3. Results
# =============================================================================

with tab["3. Results"]:
    st.header("3. Results: Product-Test-Only vs Bayesian Posterior")

    if improvement_goal == "Increase reliability":
        goal_metric_label = f"Lower bound at C{100 * current_confidence:.1f}"
        goal_threshold = desired_r_target
        reference_reliability = desired_r_target
        reference_confidence = current_confidence

        rows = [
            {
                "Method": "Product-test-only",
                "Metric": goal_metric_label,
                "Value": product_test_only_lower_current_conf,
                "Target / threshold": goal_threshold,
                "Pass": product_test_only_lower_current_conf >= goal_threshold,
            },
            {
                "Method": "Bayesian posterior",
                "Metric": goal_metric_label,
                "Value": posterior_lower_current_conf,
                "Target / threshold": goal_threshold,
                "Pass": posterior_lower_current_conf >= goal_threshold,
            },
        ]

    elif improvement_goal == "Increase confidence":
        goal_metric_label = f"Confidence / credibility at R{100 * current_r_target:.1f}"
        goal_threshold = desired_confidence
        reference_reliability = current_r_target
        reference_confidence = desired_confidence

        rows = [
            {
                "Method": "Product-test-only",
                "Metric": goal_metric_label,
                "Value": product_test_only_conf_at_current_r,
                "Target / threshold": goal_threshold,
                "Pass": product_test_only_conf_at_current_r >= goal_threshold,
            },
            {
                "Method": "Bayesian posterior",
                "Metric": goal_metric_label,
                "Value": bayesian_confidence_at_current_r,
                "Target / threshold": goal_threshold,
                "Pass": bayesian_confidence_at_current_r >= goal_threshold,
            },
        ]

    else:
        goal_metric_label = f"Lower bound at C{100 * desired_confidence:.1f}"
        goal_threshold = desired_r_target
        reference_reliability = desired_r_target
        reference_confidence = desired_confidence

        rows = [
            {
                "Method": "Product-test-only",
                "Metric": goal_metric_label,
                "Value": product_test_only_lower_desired_conf,
                "Target / threshold": goal_threshold,
                "Pass": product_test_only_lower_desired_conf >= goal_threshold,
            },
            {
                "Method": "Bayesian posterior",
                "Metric": goal_metric_label,
                "Value": posterior_lower_desired_conf,
                "Target / threshold": goal_threshold,
                "Pass": posterior_lower_desired_conf >= goal_threshold,
            },
            {
                "Method": "Bayesian posterior",
                "Metric": f"P(R ≥ R{100 * desired_r_target:.1f})",
                "Value": bayesian_confidence_at_desired_r,
                "Target / threshold": desired_confidence,
                "Pass": bayesian_confidence_at_desired_r >= desired_confidence,
            },
        ]

    df_results = pd.DataFrame(rows)

    st.subheader("Comparison table")

    st.dataframe(
        df_results.style.format(
            {
                "Value": "{:.5f}",
                "Target / threshold": "{:.5f}",
            }
        ),
        use_container_width=True,
    )

    col_result_1, col_result_2 = st.columns(2)

    with col_result_1:
        st.subheader("Prior vs posterior")

        st.plotly_chart(
            make_prior_posterior_chart(
                alpha_prior,
                beta_prior,
                alpha_post,
                beta_post,
                reference_reliability,
                reference_confidence,
            ),
            use_container_width=True,
        )

    with col_result_2:
        st.subheader("Bar-chart comparison")

        df_bar = df_results.copy()
        df_bar["Display label"] = df_bar["Method"] + "<br>" + df_bar["Metric"]

        fig_results_bar = go.Figure()

        fig_results_bar.add_trace(
            go.Bar(
                x=df_bar["Display label"],
                y=df_bar["Value"],
                text=[format_pct(x, 1) for x in df_bar["Value"]],
                textposition="auto",
                name="Result",
            )
        )

        fig_results_bar.add_hline(
            y=goal_threshold,
            line_dash="dash",
            annotation_text="Goal threshold",
            annotation_position="bottom right",
        )

        fig_results_bar.update_layout(
            title="Product-test-only vs Bayesian result",
            xaxis_title="Method and metric",
            yaxis_title="Reliability / confidence / credibility",
            yaxis=dict(range=[0, 1], tickformat=".0%"),
            height=520,
            showlegend=False,
        )

        st.plotly_chart(fig_results_bar, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Product prior mean", format_pct(product_prior_mean, 2))
    c2.metric("Product prior ESS", f"{product_prior_ess:.1f}")
    c3.metric("Posterior mean", format_pct(posterior_mean, 2))

    if improvement_goal == "Increase confidence":
        c4.metric(
            f"P(R ≥ R{100 * current_r_target:.1f})",
            format_pct(bayesian_confidence_at_current_r, 2),
        )
    elif improvement_goal == "Increase reliability":
        c4.metric(
            f"Posterior lower bound at C{100 * current_confidence:.1f}",
            format_pct(posterior_lower_current_conf, 2),
        )
    else:
        c4.metric(
            f"Posterior lower bound at C{100 * desired_confidence:.1f}",
            format_pct(posterior_lower_desired_conf, 2),
        )

    if df_results["Pass"].any():
        st.success("At least one result reaches the selected goal threshold.")
    else:
        st.warning("The selected goal is not reached with the current evidence and assumptions.")


# =============================================================================
# 4. Weibayes duration extension
# =============================================================================

if use_weibayes:
    with tab["4. Weibayes duration extension"]:
        st.header("4. Weibayes Duration Extension")

        st.markdown(
            """
This tab answers:

`What is the effect of extending test duration?`

Use this tab for a single longer-duration test group.
The mixed-duration plan has its own separate tab.

`N_equiv = n * (t_test / t_0)^beta`
"""
        )

        col_w1, col_w2, col_w3 = st.columns(3)

        with col_w1:
            target_service_time = st.number_input(
                "Target service time t0",
                min_value=1.0,
                max_value=1_000_000_000.0,
                value=1000.0,
                step=100.0,
                format="%.2f",
                key="weibayes_target_service_time",
            )

        with col_w2:
            weibull_beta = st.number_input(
                "Assumed Weibull beta",
                min_value=0.1,
                max_value=20.0,
                value=2.0,
                step=0.1,
                format="%.2f",
                key="weibayes_beta_simple",
            )

        with col_w3:
            extended_samples = st.number_input(
                "Number of samples in extended-duration test",
                min_value=0,
                max_value=100000,
                value=6,
                step=1,
                key="extended_samples",
            )

        col_w4, col_w5 = st.columns(2)

        with col_w4:
            extended_duration = st.number_input(
                "Extended test duration",
                min_value=0.0,
                max_value=1_000_000_000.0,
                value=2.0 * target_service_time,
                step=100.0,
                format="%.2f",
                key="extended_duration",
            )

        with col_w5:
            extended_failures = st.number_input(
                "Failures in extended-duration test",
                min_value=0,
                max_value=int(extended_samples),
                value=0,
                step=1,
                key="extended_failures",
            )

        df_simple_plan = pd.DataFrame(
            {
                "test_group": ["Extended duration"],
                "number_of_samples": [extended_samples],
                "test_duration": [extended_duration],
                "failures": [extended_failures],
            }
        )

        df_weibayes_simple, n_equiv_simple = weibayes_plan_to_equivalent_exposure(
            df_simple_plan,
            target_service_time,
            weibull_beta,
        )

        if extended_failures == 0:
            simple_weibayes_conf_current_r = zero_failure_confidence_at_target(
                n_equiv_simple,
                current_r_target,
            )
            simple_weibayes_lower_current_conf = zero_failure_lower_bound(
                n_equiv_simple,
                current_confidence,
            )
        else:
            simple_weibayes_conf_current_r = np.nan
            simple_weibayes_lower_current_conf = np.nan

        alpha_simple_w_post, beta_simple_w_post = posterior_beta(
            alpha_prior,
            beta_prior,
            max(0.0, n_equiv_simple - extended_failures),
            extended_failures,
        )

        simple_weibayes_post_mean = alpha_simple_w_post / (
            alpha_simple_w_post + beta_simple_w_post
        )

        simple_weibayes_bayes_conf_current_r = float(
            1.0 - beta_dist.cdf(
                current_r_target,
                alpha_simple_w_post,
                beta_simple_w_post,
            )
        )

        simple_weibayes_post_lower_current_conf = float(
            beta_dist.ppf(
                1.0 - current_confidence,
                alpha_simple_w_post,
                beta_simple_w_post,
            )
        )

        simple_rows = [
            ("Physical samples", f"{extended_samples:.0f}"),
            ("Equivalent target-life tests", f"{n_equiv_simple:.3f}"),
            (f"Weibayes confidence at R{100 * current_r_target:.1f}", format_pct(simple_weibayes_conf_current_r, 4)),
            (f"Weibayes lower bound at C{100 * current_confidence:.1f}", format_pct(simple_weibayes_lower_current_conf, 4)),
            ("Bayesian-Weibayes posterior mean", format_pct(simple_weibayes_post_mean, 4)),
            (f"Bayesian-Weibayes P(R ≥ R{100 * current_r_target:.1f})", format_pct(simple_weibayes_bayes_conf_current_r, 4)),
            (f"Bayesian-Weibayes lower bound at C{100 * current_confidence:.1f}", format_pct(simple_weibayes_post_lower_current_conf, 4)),
        ]

        st.dataframe(
            pd.DataFrame(simple_rows, columns=["Metric", "Result"]),
            use_container_width=True,
        )


# =============================================================================
# 5. Mixed duration test plan
# =============================================================================

if use_mixed_duration:
    with tab["5. Mixed duration test plan"]:
        st.header("5. Mixed Duration Test Plan")

        st.markdown(
            """
This tab answers:

`What is the result if I create a mixed-duration plan?`

Workflow:

1. Fill the mixed-duration table.
2. Click **Generate mixed-plan result**.
3. Review the demonstrated result.
4. Store the result if you want to compare it with other plans.

For each row:

`Equivalent exposure = number_of_samples * (test_duration / target_service_time)^beta`
"""
        )

        if "last_mixed_plan_result" not in st.session_state:
            st.session_state["last_mixed_plan_result"] = None

        if "stored_mixed_plan_results" not in st.session_state:
            st.session_state["stored_mixed_plan_results"] = []

        col_m1, col_m2 = st.columns(2)

        with col_m1:
            mixed_target_service_time = st.number_input(
                "Target service time t0",
                min_value=1.0,
                max_value=1_000_000_000.0,
                value=1000.0,
                step=100.0,
                format="%.2f",
                key="mixed_target_service_time",
            )

        with col_m2:
            mixed_weibull_beta = st.number_input(
                "Assumed Weibull beta",
                min_value=0.1,
                max_value=20.0,
                value=2.0,
                step=0.1,
                format="%.2f",
                key="mixed_weibull_beta",
            )

        default_mixed_plan = pd.DataFrame(
            {
                "include": [True, True],
                "test_group": ["100% service time", "200% service time"],
                "number_of_samples": [10, 3],
                "test_duration": [
                    mixed_target_service_time,
                    2.0 * mixed_target_service_time,
                ],
                "failures": [0, 0],
                "notes": [
                    "Samples tested to target service time",
                    "Samples tested to double service time",
                ],
            }
        )

        st.subheader("Step 1 — Fill the mixed-duration table")

        df_mixed_input = st.data_editor(
            default_mixed_plan,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "include": st.column_config.CheckboxColumn("Include"),
                "test_group": st.column_config.TextColumn("Test group"),
                "number_of_samples": st.column_config.NumberColumn(
                    "Number of samples",
                    min_value=0,
                    max_value=100000,
                    step=1,
                ),
                "test_duration": st.column_config.NumberColumn(
                    "Test duration",
                    min_value=0.0,
                    max_value=1_000_000_000.0,
                    step=100.0,
                    format="%.2f",
                ),
                "failures": st.column_config.NumberColumn(
                    "Failures",
                    min_value=0,
                    max_value=100000,
                    step=1,
                ),
                "notes": st.column_config.TextColumn("Notes"),
            },
            key="mixed_duration_plan_editor",
        )

        col_button_1, col_button_2 = st.columns([1, 3])

        with col_button_1:
            generate_mixed_result = st.button(
                "Generate mixed-plan result",
                type="primary",
                key="generate_mixed_plan_result",
            )

        with col_button_2:
            st.caption(
                "The result below is updated only when you click the button. "
                "This avoids recalculating while you are still editing the table."
            )

        if generate_mixed_result:
            df_mixed = df_mixed_input[df_mixed_input["include"] == True].copy()

            for col in ["number_of_samples", "test_duration", "failures"]:
                df_mixed[col] = pd.to_numeric(df_mixed[col], errors="coerce")

            df_mixed = df_mixed.dropna(
                subset=["number_of_samples", "test_duration", "failures"]
            )

            df_mixed = df_mixed[
                (df_mixed["number_of_samples"] > 0)
                & (df_mixed["test_duration"] > 0)
                & (df_mixed["failures"] >= 0)
            ].copy()

            if len(df_mixed) == 0:
                st.session_state["last_mixed_plan_result"] = None
                st.error("Enter at least one valid mixed-duration row before generating the result.")
            else:
                df_mixed_calc, mixed_n_equiv = weibayes_plan_to_equivalent_exposure(
                    df_mixed,
                    mixed_target_service_time,
                    mixed_weibull_beta,
                )

                mixed_failures = int(df_mixed_calc["failures"].sum())
                mixed_physical_samples = int(df_mixed_calc["number_of_samples"].sum())

                # Target/criterion for mixed-plan planning
                if improvement_goal == "Increase reliability":
                    mixed_target_reliability = desired_r_target
                    mixed_target_confidence = current_confidence
                elif improvement_goal == "Increase confidence":
                    mixed_target_reliability = current_r_target
                    mixed_target_confidence = desired_confidence
                else:
                    mixed_target_reliability = desired_r_target
                    mixed_target_confidence = desired_confidence

                if mixed_failures == 0:
                    mixed_conf_at_target = zero_failure_confidence_at_target(
                        mixed_n_equiv,
                        mixed_target_reliability,
                    )
                    mixed_lower_at_confidence = zero_failure_lower_bound(
                        mixed_n_equiv,
                        mixed_target_confidence,
                    )
                else:
                    mixed_conf_at_target = np.nan
                    mixed_lower_at_confidence = np.nan

                alpha_mixed_post, beta_mixed_post = posterior_beta(
                    alpha_prior,
                    beta_prior,
                    max(0.0, mixed_n_equiv - mixed_failures),
                    mixed_failures,
                )

                mixed_post_mean = alpha_mixed_post / (
                    alpha_mixed_post + beta_mixed_post
                )

                mixed_bayes_conf_at_target = float(
                    1.0 - beta_dist.cdf(
                        mixed_target_reliability,
                        alpha_mixed_post,
                        beta_mixed_post,
                    )
                )

                mixed_post_lower_at_confidence = float(
                    beta_dist.ppf(
                        1.0 - mixed_target_confidence,
                        alpha_mixed_post,
                        beta_mixed_post,
                    )
                )

                # What-can-be-done strategy data
                multiplier_grid = np.linspace(1.0, 5.0, 81)
                strategy_rows = []

                for multiplier in multiplier_grid:
                    # Strategy A: increase all durations by multiplier
                    df_duration = df_mixed.copy()
                    df_duration["test_duration"] = df_duration["test_duration"] * multiplier

                    _, n_equiv_duration = weibayes_plan_to_equivalent_exposure(
                        df_duration,
                        mixed_target_service_time,
                        mixed_weibull_beta,
                    )

                    # Strategy B: increase all sample counts by multiplier
                    df_samples = df_mixed.copy()
                    df_samples["number_of_samples"] = df_samples["number_of_samples"] * multiplier

                    _, n_equiv_samples = weibayes_plan_to_equivalent_exposure(
                        df_samples,
                        mixed_target_service_time,
                        mixed_weibull_beta,
                    )

                    if mixed_failures == 0:
                        r_duration = zero_failure_lower_bound(
                            n_equiv_duration,
                            mixed_target_confidence,
                        )
                        r_samples = zero_failure_lower_bound(
                            n_equiv_samples,
                            mixed_target_confidence,
                        )
                    else:
                        r_duration = np.nan
                        r_samples = np.nan

                    strategy_rows.append(
                        {
                            "multiplier": multiplier,
                            "reliability_by_duration_increase": r_duration,
                            "reliability_by_sample_increase": r_samples,
                            "n_equiv_duration": n_equiv_duration,
                            "n_equiv_samples": n_equiv_samples,
                        }
                    )

                df_strategy = pd.DataFrame(strategy_rows)

                duration_hit = df_strategy[
                    df_strategy["reliability_by_duration_increase"] >= mixed_target_reliability
                ]

                sample_hit = df_strategy[
                    df_strategy["reliability_by_sample_increase"] >= mixed_target_reliability
                ]

                if len(duration_hit) > 0:
                    min_duration_multiplier = float(duration_hit.iloc[0]["multiplier"])
                else:
                    min_duration_multiplier = np.nan

                if len(sample_hit) > 0:
                    min_sample_multiplier = float(sample_hit.iloc[0]["multiplier"])
                else:
                    min_sample_multiplier = np.nan

                mixed_result_rows = [
                    ("Physical samples", f"{mixed_physical_samples:.0f}"),
                    ("Equivalent target-life tests", f"{mixed_n_equiv:.3f}"),
                    ("Reliability target for planning", format_pct(mixed_target_reliability, 2)),
                    ("Confidence target for planning", format_pct(mixed_target_confidence, 2)),
                    ("Mixed-plan demonstrated reliability", format_pct(mixed_lower_at_confidence, 4)),
                    ("Mixed-plan confidence at target reliability", format_pct(mixed_conf_at_target, 4)),
                    ("Bayesian mixed-plan posterior mean", format_pct(mixed_post_mean, 4)),
                    ("Bayesian mixed-plan lower bound", format_pct(mixed_post_lower_at_confidence, 4)),
                    ("Bayesian mixed-plan confidence at target", format_pct(mixed_bayes_conf_at_target, 4)),
                    ("Minimum duration multiplier in chart", f"{min_duration_multiplier:.2f}x" if np.isfinite(min_duration_multiplier) else "Not reached up to 5x"),
                    ("Minimum sample multiplier in chart", f"{min_sample_multiplier:.2f}x" if np.isfinite(min_sample_multiplier) else "Not reached up to 5x"),
                ]

                result_record = {
                    "Plan name": None,
                    "Generated at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Physical samples": mixed_physical_samples,
                    "Equivalent target-life tests": mixed_n_equiv,
                    "Failures": mixed_failures,
                    "Weibull beta": mixed_weibull_beta,
                    "Target service time": mixed_target_service_time,
                    "Reliability target": mixed_target_reliability,
                    "Confidence target": mixed_target_confidence,
                    "Mixed-plan demonstrated reliability": mixed_lower_at_confidence,
                    "Mixed-plan confidence at target": mixed_conf_at_target,
                    "Bayesian mixed-plan posterior mean": mixed_post_mean,
                    "Bayesian mixed-plan lower bound": mixed_post_lower_at_confidence,
                    "Bayesian mixed-plan confidence at target": mixed_bayes_conf_at_target,
                    "Minimum duration multiplier": min_duration_multiplier,
                    "Minimum sample multiplier": min_sample_multiplier,
                    "detail_table": df_mixed_calc,
                    "strategy_table": df_strategy,
                    "result_table": pd.DataFrame(mixed_result_rows, columns=["Metric", "Result"]),
                }

                st.session_state["last_mixed_plan_result"] = result_record
                st.success("Mixed-plan result generated.")

        last_result = st.session_state.get("last_mixed_plan_result")

        if last_result is None:
            st.info("Fill the table and click **Generate mixed-plan result** to show the demonstrated result.")
        else:
            st.subheader("Step 2 — Mixed-plan demonstrated result")

            st.dataframe(
                last_result["result_table"],
                use_container_width=True,
            )

            st.subheader("Generated mixed-plan details")

            st.dataframe(
                last_result["detail_table"][
                    [
                        "test_group",
                        "number_of_samples",
                        "test_duration",
                        "duration_ratio",
                        "equivalent_exposure_per_sample",
                        "total_equivalent_exposure",
                        "failures",
                        "notes",
                    ]
                ].style.format(
                    {
                        "number_of_samples": "{:.0f}",
                        "test_duration": "{:.2f}",
                        "duration_ratio": "{:.2f}",
                        "equivalent_exposure_per_sample": "{:.2f}",
                        "total_equivalent_exposure": "{:.2f}",
                        "failures": "{:.0f}",
                    }
                ),
                use_container_width=True,
            )

            st.subheader("Step 3 — Store this mixed-plan result")

            col_store_mixed_1, col_store_mixed_2 = st.columns([2, 1])

            with col_store_mixed_1:
                mixed_plan_name = st.text_input(
                    "Mixed-plan name",
                    value=f"Mixed plan {len(st.session_state['stored_mixed_plan_results']) + 1}",
                    key="mixed_plan_name_input",
                )

            with col_store_mixed_2:
                store_mixed_clicked = st.button(
                    "Store mixed-plan result",
                    key="store_mixed_plan_result",
                )

            if store_mixed_clicked:
                stored_record = {
                    key: value
                    for key, value in last_result.items()
                    if key not in ["detail_table", "strategy_table", "result_table"]
                }
                stored_record["Plan name"] = mixed_plan_name

                st.session_state["stored_mixed_plan_results"].append(stored_record)

                # Also store it in the general stored plans table for comparison with baseline plans.
                general_plan_row = build_plan_summary_row(
                    plan_name=mixed_plan_name,
                    plan_type="Mixed-duration Weibayes plan",
                    n_physical=last_result["Physical samples"],
                    n_equiv=last_result["Equivalent target-life tests"],
                    r_target=last_result["Reliability target"],
                    confidence=last_result["Confidence target"],
                    test_only_lower=last_result["Mixed-plan demonstrated reliability"],
                    confidence_at_target=last_result["Mixed-plan confidence at target"],
                    posterior_mean=last_result["Bayesian mixed-plan posterior mean"],
                    posterior_lower=last_result["Bayesian mixed-plan lower bound"],
                    posterior_conf_at_target=last_result["Bayesian mixed-plan confidence at target"],
                )

                st.session_state["stored_plans"].append(general_plan_row)

                st.success(f"Stored mixed-plan result: {mixed_plan_name}")

            if len(st.session_state["stored_mixed_plan_results"]) > 0:
                st.subheader("Stored mixed-plan demonstrated results")

                df_stored_mixed = pd.DataFrame(st.session_state["stored_mixed_plan_results"])

                st.dataframe(
                    df_stored_mixed.style.format(
                        {
                            "Physical samples": "{:.0f}",
                            "Equivalent target-life tests": "{:.3f}",
                            "Failures": "{:.0f}",
                            "Weibull beta": "{:.3f}",
                            "Target service time": "{:.2f}",
                            "Reliability target": "{:.5f}",
                            "Confidence target": "{:.5f}",
                            "Mixed-plan demonstrated reliability": "{:.5f}",
                            "Mixed-plan confidence at target": "{:.5f}",
                            "Bayesian mixed-plan posterior mean": "{:.5f}",
                            "Bayesian mixed-plan lower bound": "{:.5f}",
                            "Bayesian mixed-plan confidence at target": "{:.5f}",
                            "Minimum duration multiplier": "{:.3f}",
                            "Minimum sample multiplier": "{:.3f}",
                        }
                    ),
                    use_container_width=True,
                )

                csv_mixed = df_stored_mixed.to_csv(index=False)

                st.download_button(
                    "Download stored mixed plans as CSV",
                    data=csv_mixed,
                    file_name="stored_mixed_duration_plans.csv",
                    mime="text/csv",
                )

                if st.button("Clear stored mixed-plan results"):
                    st.session_state["stored_mixed_plan_results"] = []
                    st.rerun()

            st.subheader("What can be done to reach the reliability target?")

            st.markdown(
                """
The chart below compares two strategies:

1. **Increase test duration**: multiply all test durations by the same factor.
2. **Increase sample count**: multiply all sample counts by the same factor while keeping durations unchanged.

The y-axis shows the demonstrated reliability at the selected confidence level.
"""
            )

            col_need_1, col_need_2 = st.columns(2)

            if np.isfinite(last_result["Minimum duration multiplier"]):
                col_need_1.metric(
                    "Minimum duration multiplier in chart",
                    f"{last_result['Minimum duration multiplier']:.2f}x",
                )
            else:
                col_need_1.metric(
                    "Minimum duration multiplier in chart",
                    "Not reached up to 5x",
                )

            if np.isfinite(last_result["Minimum sample multiplier"]):
                col_need_2.metric(
                    "Minimum sample multiplier in chart",
                    f"{last_result['Minimum sample multiplier']:.2f}x",
                )
            else:
                col_need_2.metric(
                    "Minimum sample multiplier in chart",
                    "Not reached up to 5x",
                )

            df_strategy = last_result["strategy_table"]

            fig_strategy = go.Figure()

            fig_strategy.add_trace(
                go.Scatter(
                    x=df_strategy["multiplier"],
                    y=df_strategy["reliability_by_duration_increase"],
                    mode="lines",
                    name="Increase all durations",
                )
            )

            fig_strategy.add_trace(
                go.Scatter(
                    x=df_strategy["multiplier"],
                    y=df_strategy["reliability_by_sample_increase"],
                    mode="lines",
                    name="Increase sample count",
                )
            )

            fig_strategy.add_hline(
                y=last_result["Reliability target"],
                line_dash="dash",
                annotation_text="Reliability target",
                annotation_position="bottom right",
            )

            fig_strategy.update_layout(
                title="How to reach the reliability target",
                xaxis_title="Multiplier applied to duration or sample count",
                yaxis_title=f"Demonstrated reliability at C{100 * last_result['Confidence target']:.1f}",
                yaxis=dict(range=[0, 1], tickformat=".0%"),
                height=550,
                legend_title="Strategy",
            )

            st.plotly_chart(fig_strategy, use_container_width=True)

            st.warning(
                "This mixed-duration calculation is a simplified zero-failure Weibayes demonstration. "
                "If failures are observed, use a full Weibull likelihood with failure times and censoring times."
            )




# =============================================================================
# 6. What-if analysis
# =============================================================================

with tab["6. What-if analysis"]:
    st.header("6. What-if Analysis")

    st.markdown(
        """
This tab answers:

`If the prior mean stays the same, how strong must the prior ESS be to reach the selected goal?`

The x-axis is product-level prior ESS.
The y-axis is the metric that matches the selected goal.
"""
    )

    ess_grid = [
        0.1,
        0.5,
        1,
        2,
        5,
        10,
        20,
        30,
        50,
        75,
        100,
        150,
        200,
        300,
        500,
    ]

    rows = []

    for ess_i in ess_grid:
        alpha_i, beta_i = beta_from_mean_ess(
            product_prior_mean,
            ess_i,
        )

        ap_i, bp_i = posterior_beta(
            alpha_i,
            beta_i,
            n_successes,
            n_failures,
        )

        posterior_mean_i = ap_i / (ap_i + bp_i)

        lower_current_conf_i = float(
            beta_dist.ppf(
                1.0 - current_confidence,
                ap_i,
                bp_i,
            )
        )

        lower_desired_conf_i = float(
            beta_dist.ppf(
                1.0 - desired_confidence,
                ap_i,
                bp_i,
            )
        )

        confidence_at_current_r_i = float(
            1.0 - beta_dist.cdf(
                current_r_target,
                ap_i,
                bp_i,
            )
        )

        confidence_at_desired_r_i = float(
            1.0 - beta_dist.cdf(
                desired_r_target,
                ap_i,
                bp_i,
            )
        )

        if improvement_goal == "Increase reliability":
            goal_metric = lower_current_conf_i
            goal_threshold = desired_r_target
            goal_metric_label = f"Posterior lower bound at C{100 * current_confidence:.1f}"

        elif improvement_goal == "Increase confidence":
            goal_metric = confidence_at_current_r_i
            goal_threshold = desired_confidence
            goal_metric_label = f"P(R ≥ R{100 * current_r_target:.1f})"

        else:
            goal_metric = lower_desired_conf_i
            goal_threshold = desired_r_target
            goal_metric_label = f"Posterior lower bound at C{100 * desired_confidence:.1f}"

        rows.append(
            {
                "product_prior_ESS": ess_i,
                "posterior_mean": posterior_mean_i,
                "posterior_lower_at_current_confidence": lower_current_conf_i,
                "posterior_lower_at_desired_confidence": lower_desired_conf_i,
                "P_R_above_current_target": confidence_at_current_r_i,
                "P_R_above_desired_target": confidence_at_desired_r_i,
                "goal_metric": goal_metric,
                "goal_threshold": goal_threshold,
                "goal_pass": goal_metric >= goal_threshold,
            }
        )

    df_what_if = pd.DataFrame(rows)

    passing_rows = df_what_if[df_what_if["goal_pass"] == True]

    c1, c2 = st.columns(2)

    if len(passing_rows) > 0:
        min_ess_reaching_goal = float(passing_rows.iloc[0]["product_prior_ESS"])
        c1.metric(
            "Minimum prior ESS in grid reaching goal",
            f"{min_ess_reaching_goal:.1f}",
        )
    else:
        c1.metric(
            "Minimum prior ESS in grid reaching goal",
            "Not reached",
        )

    c2.metric(
        "Goal metric being checked",
        goal_metric_label,
    )

    fig_what_if = go.Figure()

    fig_what_if.add_trace(
        go.Scatter(
            x=df_what_if["product_prior_ESS"],
            y=df_what_if["goal_metric"],
            mode="lines+markers",
            name=goal_metric_label,
        )
    )

    fig_what_if.add_hline(
        y=goal_threshold,
        line_dash="dash",
        annotation_text="Goal threshold",
        annotation_position="bottom right",
    )

    fig_what_if.update_layout(
        title="What-if: effect of prior ESS on selected goal",
        xaxis_title="Product-level prior ESS",
        yaxis_title="Goal metric",
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        height=500,
    )

    st.plotly_chart(fig_what_if, use_container_width=True)

    st.dataframe(
        df_what_if.style.format(
            {
                "product_prior_ESS": "{:.1f}",
                "posterior_mean": "{:.5f}",
                "posterior_lower_at_current_confidence": "{:.5f}",
                "posterior_lower_at_desired_confidence": "{:.5f}",
                "P_R_above_current_target": "{:.5f}",
                "P_R_above_desired_target": "{:.5f}",
                "goal_metric": "{:.5f}",
                "goal_threshold": "{:.5f}",
            }
        ),
        use_container_width=True,
    )


# =============================================================================
# 7. Summary and plan comparison
# =============================================================================

with tab["7. Summary & plan comparison"]:
    st.header("7. Summary & Plan Comparison")

    summary_rows = [
        ("Calculation mode", calculation_mode),
        ("Calculated output", f"{calculated_output_label}: {calculated_output_display}"),
        ("Current reliability target", format_pct(current_r_target, 4)),
        ("Current confidence", format_pct(current_confidence, 4)),
        ("Improvement goal", improvement_goal),
        ("Desired reliability", format_pct(desired_r_target, 4)),
        ("Desired confidence", format_pct(desired_confidence, 4)),
        ("Tested products", f"{n_tested:.0f}"),
        ("Successes", f"{n_successes:.0f}"),
        ("Failures", f"{n_failures:.0f}"),
        ("Product-test-only lower bound at current confidence", format_pct(product_test_only_lower_current_conf, 4)),
        ("Product-test-only lower bound at desired confidence", format_pct(product_test_only_lower_desired_conf, 4)),
        ("Product-test-only confidence at current R", format_pct(product_test_only_conf_at_current_r, 4)),
        ("Prior model", prior_model),
        ("Product prior mean", format_pct(product_prior_mean, 4)),
        ("Product prior ESS", f"{product_prior_ess:.3f}"),
        ("Alpha prior", f"{alpha_prior:.6f}"),
        ("Beta prior", f"{beta_prior:.6f}"),
        ("Posterior mean", format_pct(posterior_mean, 4)),
        ("Posterior lower bound at current confidence", format_pct(posterior_lower_current_conf, 4)),
        ("Posterior lower bound at desired confidence", format_pct(posterior_lower_desired_conf, 4)),
        ("Bayesian P(R ≥ current R)", format_pct(bayesian_confidence_at_current_r, 4)),
        ("Bayesian P(R ≥ desired R)", format_pct(bayesian_confidence_at_desired_r, 4)),
    ]

    summary_df = pd.DataFrame(
        summary_rows,
        columns=["Item", "Result"],
    )

    st.subheader("Current result summary")

    st.dataframe(
        summary_df,
        use_container_width=True,
    )

    st.subheader("Store and compare testing plans")

    col_store_1, col_store_2 = st.columns([2, 1])

    with col_store_1:
        plan_name = st.text_input(
            "Plan name",
            value=f"Plan {len(st.session_state['stored_plans']) + 1}",
            key="plan_name_input",
        )

    with col_store_2:
        store_clicked = st.button("Store current plan")

    if store_clicked:
        current_plan_row = build_plan_summary_row(
            plan_name=plan_name,
            plan_type="Current product test + Bayesian update",
            n_physical=n_tested,
            n_equiv=float(n_tested),
            r_target=current_r_target,
            confidence=current_confidence,
            test_only_lower=product_test_only_lower_current_conf,
            confidence_at_target=product_test_only_conf_at_current_r,
            posterior_mean=posterior_mean,
            posterior_lower=posterior_lower_current_conf,
            posterior_conf_at_target=bayesian_confidence_at_current_r,
        )

        st.session_state["stored_plans"].append(current_plan_row)

        st.success(f"Stored plan: {plan_name}")

    if len(st.session_state["stored_plans"]) > 0:
        df_stored_plans = pd.DataFrame(st.session_state["stored_plans"])

        st.dataframe(
            df_stored_plans.style.format(
                {
                    "Physical samples": "{:.0f}",
                    "Equivalent tests": "{:.3f}",
                    "Reliability target": "{:.5f}",
                    "Confidence target": "{:.5f}",
                    "Test-only lower bound": "{:.5f}",
                    "Test-only confidence at target": "{:.5f}",
                    "Bayesian posterior mean": "{:.5f}",
                    "Bayesian lower bound": "{:.5f}",
                    "Bayesian confidence at target": "{:.5f}",
                }
            ),
            use_container_width=True,
        )

        fig_plan_compare = go.Figure()

        fig_plan_compare.add_trace(
            go.Bar(
                x=df_stored_plans["Plan name"],
                y=df_stored_plans["Test-only lower bound"],
                name="Test-only lower bound",
            )
        )

        fig_plan_compare.add_trace(
            go.Bar(
                x=df_stored_plans["Plan name"],
                y=df_stored_plans["Bayesian lower bound"],
                name="Bayesian lower bound",
            )
        )

        fig_plan_compare.add_hline(
            y=current_r_target,
            line_dash="dash",
            annotation_text="Current reliability target",
            annotation_position="bottom right",
        )

        fig_plan_compare.update_layout(
            title="Stored plan comparison",
            xaxis_title="Plan",
            yaxis_title="Reliability",
            yaxis=dict(range=[0, 1], tickformat=".0%"),
            barmode="group",
            height=500,
        )

        st.plotly_chart(fig_plan_compare, use_container_width=True)

        csv_data = df_stored_plans.to_csv(index=False)

        st.download_button(
            "Download stored plans as CSV",
            data=csv_data,
            file_name="stored_reliability_testing_plans.csv",
            mime="text/csv",
        )

        if st.button("Clear stored plans"):
            st.session_state["stored_plans"] = []
            st.rerun()
    else:
        st.info("No stored plans yet. Store the current plan to start comparing alternatives.")

    summary_text = "\n".join(
        [
            f"{row['Item']}: {row['Result']}"
            for _, row in summary_df.iterrows()
        ]
    )

    st.download_button(
        "Download current summary as TXT",
        data=summary_text,
        file_name="bayesian_reliability_current_summary.txt",
        mime="text/plain",
    )
