
# reliability_verification_pathway_app_v15.py
#
# Reliability verification pathway app.
#
# Improvements vs v14:
# - Removed Mask 1 / Mask 2 / Mask 3 layout.
# - Added one consistent input table where inactive cells are greyed out / disabled.
# - Duration or cycles are always selected as the exposure unit.
# - If lifetime ratio is active, the input table shows the lifetime ratio.
# - The raw "testing-plan table" is hidden. The user works with a guided input table instead.
# - Prior reliability by component remains visible when Bayesian update is active.

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.io as pio

from scipy.stats import beta as beta_dist
from math import log, ceil


# =============================================================================
# Page setup
# =============================================================================

st.set_page_config(
    page_title="Reliability Verification Pathway Builder",
    layout="wide",
)


# =============================================================================
# Visual styling
# =============================================================================

st.markdown(
    """
<style>
/* App background */
.stApp {
    background: linear-gradient(180deg, #f7f9fc 0%, #eef3f8 100%);
}

/* Main container */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Typography */
h1 {
    color: #0b1f3a;
    font-weight: 800;
    letter-spacing: -0.02em;
}

h2, h3 {
    color: #17324d;
    font-weight: 750;
}

/* Section header block */
.section-card {
    border-radius: 18px;
    padding: 18px 22px;
    background: linear-gradient(135deg, #0b1f3a 0%, #1f5f8b 100%);
    color: white;
    margin-top: 1rem;
    margin-bottom: 1rem;
    box-shadow: 0 10px 28px rgba(11, 31, 58, 0.16);
}

.section-card h2 {
    color: white;
    margin: 0;
    font-size: 1.35rem;
}

.section-card p {
    color: rgba(255,255,255,0.88);
    margin: 0.35rem 0 0 0;
}

/* Soft cards */
.soft-card {
    border: 1px solid #d9e3ec;
    border-radius: 16px;
    padding: 16px 18px;
    background: rgba(255,255,255,0.92);
    box-shadow: 0 6px 18px rgba(31, 95, 139, 0.08);
    margin-bottom: 1rem;
}

/* Result cards */
.result-card {
    border-radius: 18px;
    padding: 18px;
    background: linear-gradient(135deg, #ffffff 0%, #f2f7fb 100%);
    border: 1px solid #d6e5f0;
    box-shadow: 0 8px 24px rgba(31, 95, 139, 0.10);
}

/* Highlight cards */
.success-card {
    border-left: 7px solid #1b8a5a;
    border-radius: 14px;
    padding: 14px 16px;
    background: #edf8f2;
    color: #123524;
    margin: 0.75rem 0;
}

.warning-card {
    border-left: 7px solid #c47f00;
    border-radius: 14px;
    padding: 14px 16px;
    background: #fff7e6;
    color: #3c2b06;
    margin: 0.75rem 0;
}

/* Data editor/dataframe polish */
[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 4px 14px rgba(11, 31, 58, 0.06);
}

[data-testid="stDataEditor"] {
    border-radius: 14px;
    overflow: hidden;
}

/* Buttons */
.stButton > button {
    border-radius: 12px;
    font-weight: 700;
    border: 1px solid #1f5f8b;
    transition: all 0.15s ease-in-out;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(31, 95, 139, 0.20);
}

/* Primary buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #1769aa 0%, #0b4f79 100%);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 999px;
    padding: 8px 18px;
    background-color: #e6eef6;
    color: #17324d;
    font-weight: 650;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1769aa 0%, #0b4f79 100%) !important;
    color: white !important;
}

/* Expander */
.streamlit-expanderHeader {
    font-weight: 700;
    color: #17324d;
}

/* Captions */
[data-testid="stCaptionContainer"] {
    color: #5f7285;
}

/* Metrics */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.88);
    border: 1px solid #d9e3ec;
    border-radius: 16px;
    padding: 14px 16px;
    box-shadow: 0 5px 16px rgba(31, 95, 139, 0.08);
}

/* Inputs */
[data-baseweb="input"], [data-baseweb="select"] {
    border-radius: 12px;
}

/* Hide Streamlit decoration line */
[data-testid="stDecoration"] {
    background: linear-gradient(90deg, #1769aa, #1b8a5a);
}
</style>
""",
    unsafe_allow_html=True,
)


def section_header(title, subtitle=""):
    st.markdown(
        f"""
<div class="section-card">
  <h2>{title}</h2>
  <p>{subtitle}</p>
</div>
""",
        unsafe_allow_html=True,
    )


def soft_note(title, body):
    st.markdown(
        f"""
<div class="soft-card">
  <div style="font-size: 1rem; font-weight: 800; color: #17324d;">{title}</div>
  <div style="font-size: 0.92rem; color: #41576b; margin-top: 0.35rem;">{body}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def status_box(kind, text):
    css_class = "success-card" if kind == "success" else "warning-card"
    st.markdown(
        f"""<div class="{css_class}">{text}</div>""",
        unsafe_allow_html=True,
    )

st.markdown(
    """
<div style="
border-radius: 24px;
padding: 26px 30px;
background: linear-gradient(135deg, #081b33 0%, #1769aa 58%, #1b8a5a 100%);
color: white;
box-shadow: 0 14px 34px rgba(8, 27, 51, 0.22);
margin-bottom: 1.2rem;
">
  <div style="font-size: 0.88rem; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.85;">
    Reliability Verification
  </div>
  <div style="font-size: 2.15rem; font-weight: 850; line-height: 1.12; margin-top: 0.35rem;">
    Pathway Builder
  </div>
  <div style="font-size: 1rem; opacity: 0.9; max-width: 900px; margin-top: 0.55rem;">
    Define the system, select the verification pathway, enter guided inputs, and compare demonstrated reliability results.
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# Helper functions
# =============================================================================

def reset_pathway_result():
    st.session_state["last_verification_result"] = None


def format_pct(x, digits=2):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{100 * x:.{digits}f}%"


def beta_from_mean_ess(mean, ess):
    mean = float(np.clip(mean, 1e-9, 1.0 - 1e-9))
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


def zero_failure_confidence_at_target(n_equiv, reliability_target):
    if n_equiv <= 0:
        return 0.0
    if reliability_target <= 0 or reliability_target >= 1:
        return np.nan
    return float(1.0 - reliability_target ** n_equiv)


def required_zero_failure_samples(reliability_target, confidence):
    if reliability_target <= 0 or reliability_target >= 1:
        return np.nan
    if confidence <= 0 or confidence >= 1:
        return np.nan
    return int(ceil(log(1.0 - confidence) / log(reliability_target)))


def required_samples_binomial_search(reliability_target, confidence, failures, max_n=250000):
    failures = int(failures)
    start_n = max(failures + 1, 1)

    for n in range(start_n, max_n + 1):
        successes = n - failures
        lower = binomial_lower_bound(successes, failures, confidence)
        if lower >= reliability_target:
            return n

    return np.nan


def achieved_confidence_search(n, reliability_target, failures, tol=1e-6):
    n = int(n)
    failures = int(failures)
    successes = n - failures

    if n <= 0 or failures < 0 or failures > n or successes <= 0:
        return np.nan

    if failures == 0:
        return zero_failure_confidence_at_target(n, reliability_target)

    low = 1e-9
    high = 0.999999

    if binomial_lower_bound(successes, failures, low) < reliability_target:
        return 0.0

    for _ in range(80):
        mid = (low + high) / 2.0
        lower_mid = binomial_lower_bound(successes, failures, mid)

        if lower_mid >= reliability_target:
            low = mid
        else:
            high = mid

        if high - low < tol:
            break

    return float(low)


def safe_beta_pdf(x, alpha, beta_param):
    y = beta_dist.pdf(x, alpha, beta_param)
    return np.where(np.isfinite(y), y, np.nan)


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


def compute_plan_exposure(df_plan, use_lifetime_ratio, weibull_beta):
    df = df_plan.copy()

    if use_lifetime_ratio:
        df["lifetime_ratio"] = df["test_exposure"] / df["target_exposure"]
        df["equivalent_exposure_per_sample"] = df["lifetime_ratio"] ** weibull_beta
    else:
        df["lifetime_ratio"] = 1.0
        df["equivalent_exposure_per_sample"] = 1.0

    df["total_equivalent_exposure"] = (
        df["number_of_samples"] * df["equivalent_exposure_per_sample"]
    )

    return df


def make_module_card(title, selected, description):
    status = "ACTIVE" if selected else "OFF"
    border = "#1b8a5a" if selected else "#b7c5d3"
    background = "linear-gradient(135deg, #ecf9f2 0%, #ffffff 100%)" if selected else "linear-gradient(135deg, #f3f6f9 0%, #ffffff 100%)"
    badge_bg = "#1b8a5a" if selected else "#7d8ea0"
    icon = "✓" if selected else "○"

    st.markdown(
        f"""
<div style="
border: 1.5px solid {border};
border-radius: 18px;
padding: 16px 16px;
background: {background};
min-height: 152px;
box-shadow: 0 7px 20px rgba(31, 95, 139, 0.08);
">
<div style="
display: inline-block;
padding: 4px 10px;
border-radius: 999px;
font-size: 12px;
font-weight: 800;
color: white;
background: {badge_bg};
">{icon} {status}</div>
<div style="font-size: 17px; font-weight: 850; margin-top: 10px; color: #17324d;">{title}</div>
<div style="font-size: 13px; margin-top: 8px; color: #41576b; line-height: 1.35;">{description}</div>
</div>
""",
        unsafe_allow_html=True,
    )

def make_lifetime_ratio_chart(selected_ratio, selected_beta):
    ratio_grid = np.linspace(0.25, 4.0, 151)

    beta_values = [0.5, 1.0, 2.0, 3.0, selected_beta]
    beta_values = sorted(list(set([round(float(x), 3) for x in beta_values])))

    fig = go.Figure()

    for beta_i in beta_values:
        fig.add_trace(
            go.Scatter(
                x=ratio_grid,
                y=ratio_grid ** beta_i,
                mode="lines",
                name=f"beta = {beta_i:g}",
            )
        )

    selected_equivalent = selected_ratio ** selected_beta

    fig.add_trace(
        go.Scatter(
            x=[selected_ratio],
            y=[selected_equivalent],
            mode="markers",
            marker=dict(size=12),
            name="Selected point",
        )
    )

    fig.add_vline(
        x=selected_ratio,
        line_dash="dash",
        annotation_text=f"ratio = {selected_ratio:.2f}x",
        annotation_position="top left",
    )

    fig.add_hline(
        y=selected_equivalent,
        line_dash="dot",
        annotation_text=f"equiv/sample = {selected_equivalent:.2f}",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title="Visual impact of lifetime ratio",
        xaxis_title="Lifetime ratio = test exposure / target exposure",
        yaxis_title="Equivalent target-life tests per physical sample",
        height=530,
        legend_title="Weibull beta",
    )

    return fig


def make_result_bar_chart(test_only_reliability, posterior_lower, reliability_target, use_prior):
    fig = go.Figure()

    x_values = ["Target reliability", "Test-only demonstrated reliability"]
    y_values = [reliability_target, test_only_reliability]
    text_values = [format_pct(reliability_target, 1), format_pct(test_only_reliability, 1)]

    if use_prior:
        x_values.append("Bayesian posterior lower bound")
        y_values.append(posterior_lower)
        text_values.append(format_pct(posterior_lower, 1))

    fig.add_trace(
        go.Bar(
            x=x_values,
            y=y_values,
            text=text_values,
            textposition="auto",
        )
    )

    fig.add_hline(
        y=reliability_target,
        line_dash="dash",
        annotation_text="Reliability target",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title="Verification result comparison",
        xaxis_title="Metric",
        yaxis_title="Reliability",
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        height=500,
        showlegend=False,
    )

    return fig



def final_reliability_metric(result):
    """
    Return the reliability metric that should be emphasized as the final result.

    If prior knowledge is active, the Bayesian posterior lower bound is the final
    reliability result. Otherwise, the product-test-only demonstrated reliability is used.
    """
    if result.get("use_prior", False):
        return (
            "Bayesian posterior lower bound",
            result["posterior_lower"],
            "Bayesian posterior confidence at target",
            result["posterior_confidence_at_target"],
        )

    return (
        "Test-only demonstrated reliability",
        result["test_only_demonstrated_reliability"],
        "Test-only confidence at target",
        result["test_only_confidence_at_target"],
    )


def make_final_result_cards(result):
    final_label, final_r, confidence_label, final_c = final_reliability_metric(result)

    pass_result = np.isfinite(final_r) and final_r >= result["reliability_target"]
    status = "PASS" if pass_result else "REVIEW"
    status_color = "#1b8a5a" if pass_result else "#c47f00"
    status_bg = "#edf8f2" if pass_result else "#fff7e6"

    st.markdown(
        f"""
<div class="result-card">
  <div style="display:flex; justify-content:space-between; align-items:center; gap: 16px; flex-wrap: wrap;">
    <div>
      <div style="font-size:0.78rem; font-weight:850; letter-spacing:0.08em; text-transform:uppercase; color:#5f7285;">
        Final reliability result
      </div>
      <div style="font-size:1.75rem; font-weight:900; color:#0b1f3a; margin-top:4px;">
        {format_pct(final_r, 2)}
      </div>
      <div style="font-size:0.95rem; color:#41576b; margin-top:2px;">
        {final_label}
      </div>
    </div>
    <div style="text-align:right;">
      <div style="display:inline-block; padding:6px 13px; border-radius:999px; background:{status_bg}; color:{status_color}; font-weight:900;">
        {status}
      </div>
      <div style="font-size:0.85rem; color:#5f7285; margin-top:8px;">
        Target: {format_pct(result["reliability_target"], 2)}
      </div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    col_a, col_b, col_c = st.columns(3)
    col_a.metric(confidence_label, format_pct(final_c, 2))
    col_b.metric("Physical samples", f"{result['total_physical_samples']:.0f}")
    col_c.metric("Equivalent tests", f"{result['total_equivalent_tests']:.2f}")

    if pass_result:
        status_box(
            "success",
            f"<b>Result above target.</b> {final_label} = {format_pct(final_r, 2)}, "
            f"above the reliability target {format_pct(result['reliability_target'], 2)}."
        )
    else:
        status_box(
            "warning",
            f"<b>Result below target.</b> {final_label} = {format_pct(final_r, 2)}, "
            f"below the reliability target {format_pct(result['reliability_target'], 2)}."
        )

def make_reliability_vs_samples_chart(
    reliability_target,
    confidence,
    design_n,
    design_r,
    failures,
    use_lifetime_ratio,
):
    confidence_values = [0.80, 0.90, 0.95, 0.99, confidence]
    confidence_values = sorted(list(set([round(float(c), 4) for c in confidence_values])))

    ref_required = required_samples_binomial_search(
        reliability_target,
        confidence,
        failures,
        max_n=250000,
    )

    if not np.isfinite(ref_required):
        ref_required = design_n

    n_max = int(max(20, design_n * 2.0, ref_required * 1.3))
    n_max = min(max(n_max, 30), 5000)

    n_grid = np.arange(max(failures + 1, 1), n_max + 1)

    fig = go.Figure()

    for c_i in confidence_values:
        r_values = []
        for n_i in n_grid:
            successes_i = int(n_i - failures)
            if failures == 0:
                r_i = zero_failure_lower_bound(n_i, c_i)
            else:
                r_i = binomial_lower_bound(successes_i, failures, c_i)
            r_values.append(r_i)

        fig.add_trace(
            go.Scatter(
                x=n_grid,
                y=r_values,
                mode="lines",
                name=f"C = {100*c_i:.0f}%",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[design_n],
            y=[design_r],
            mode="markers",
            marker=dict(size=13),
            name="Design test",
        )
    )

    fig.add_hline(
        y=reliability_target,
        line_dash="dash",
        annotation_text="Reliability target",
        annotation_position="bottom right",
    )

    x_axis_title = "Equivalent target-life tests" if use_lifetime_ratio else "Number of samples"

    fig.update_layout(
        title="Demonstrated reliability vs sample count",
        xaxis_title=x_axis_title,
        yaxis_title="Demonstrated reliability R",
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        height=540,
        legend_title="Confidence level",
    )

    return fig


def make_prior_posterior_chart(alpha_prior, beta_prior, alpha_post, beta_post, reliability_target, confidence):
    x_candidates = [
        beta_dist.ppf(0.001, alpha_prior, beta_prior),
        beta_dist.ppf(0.999, alpha_prior, beta_prior),
        beta_dist.ppf(0.001, alpha_post, beta_post),
        beta_dist.ppf(0.999, alpha_post, beta_post),
        reliability_target,
    ]

    x_low = max(0.001, float(np.nanmin(x_candidates)) - 0.01)
    x_high = min(0.999, float(np.nanmax(x_candidates)) + 0.01)

    if x_high <= x_low:
        x_low = 0.001
        x_high = 0.999

    x = np.linspace(x_low, x_high, 1000)

    posterior_mean = alpha_post / (alpha_post + beta_post)
    posterior_lower = beta_dist.ppf(1.0 - confidence, alpha_post, beta_post)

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
            name="Product posterior",
        )
    )

    fig.add_vline(
        x=reliability_target,
        line_dash="dash",
        annotation_text="Target",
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
        title="Product prior and posterior reliability distribution",
        xaxis_title="Reliability",
        yaxis_title="Density",
        height=520,
        legend_title="Distribution",
    )

    return fig


def make_component_prior_chart(df_prior):
    x_min = max(0.001, float(df_prior["supported_reliability"].min()) - 0.20)
    x_max = min(0.999, float(df_prior["supported_reliability"].max()) + 0.10)

    if x_max <= x_min:
        x_min = 0.001
        x_max = 0.999

    x = np.linspace(x_min, x_max, 1000)

    fig = go.Figure()

    for _, row in df_prior.iterrows():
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
        title="Component-level prior distributions",
        xaxis_title="Component reliability",
        yaxis_title="Density",
        height=520,
        legend_title="Component prior",
    )

    return fig


def make_optimization_chart(
    base_df,
    reliability_target,
    confidence,
    use_lifetime_ratio,
    weibull_beta,
):
    multiplier_grid = np.linspace(1.0, 5.0, 81)

    rows = []

    for multiplier in multiplier_grid:
        df_duration = base_df.copy()
        if use_lifetime_ratio:
            df_duration["test_exposure"] = df_duration["test_exposure"] * multiplier
        df_duration_calc = compute_plan_exposure(
            df_duration,
            use_lifetime_ratio,
            weibull_beta,
        )
        n_equiv_duration = float(df_duration_calc["total_equivalent_exposure"].sum())

        df_samples = base_df.copy()
        df_samples["number_of_samples"] = df_samples["number_of_samples"] * multiplier
        df_samples_calc = compute_plan_exposure(
            df_samples,
            use_lifetime_ratio,
            weibull_beta,
        )
        n_equiv_samples = float(df_samples_calc["total_equivalent_exposure"].sum())

        r_duration = zero_failure_lower_bound(n_equiv_duration, confidence)
        r_samples = zero_failure_lower_bound(n_equiv_samples, confidence)

        rows.append(
            {
                "multiplier": multiplier,
                "demonstrated_reliability_by_duration": r_duration,
                "demonstrated_reliability_by_samples": r_samples,
                "equivalent_tests_by_duration": n_equiv_duration,
                "equivalent_tests_by_samples": n_equiv_samples,
            }
        )

    df = pd.DataFrame(rows)

    duration_hit = df[df["demonstrated_reliability_by_duration"] >= reliability_target]
    samples_hit = df[df["demonstrated_reliability_by_samples"] >= reliability_target]

    duration_multiplier = (
        float(duration_hit.iloc[0]["multiplier"]) if len(duration_hit) > 0 else np.nan
    )
    samples_multiplier = (
        float(samples_hit.iloc[0]["multiplier"]) if len(samples_hit) > 0 else np.nan
    )

    fig = go.Figure()

    if use_lifetime_ratio:
        fig.add_trace(
            go.Scatter(
                x=df["multiplier"],
                y=df["demonstrated_reliability_by_duration"],
                mode="lines",
                name="Increase test exposure",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=df["multiplier"],
            y=df["demonstrated_reliability_by_samples"],
            mode="lines",
            name="Increase sample count",
        )
    )

    fig.add_hline(
        y=reliability_target,
        line_dash="dash",
        annotation_text="Reliability target",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title="How to reach the reliability target",
        xaxis_title="Multiplier applied to exposure or samples",
        yaxis_title=f"Demonstrated reliability at C{100 * confidence:.1f}",
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        height=520,
        legend_title="Strategy",
    )

    return df, fig, duration_multiplier, samples_multiplier



pio.templates.default = "plotly_white"

# =============================================================================
# Session state
# =============================================================================

if "stored_pathway_results" not in st.session_state:
    st.session_state["stored_pathway_results"] = []

if "last_verification_result" not in st.session_state:
    st.session_state["last_verification_result"] = None


# =============================================================================
# 0. System and components definition
# =============================================================================

section_header("0. System and Components Definition", "Define the system boundary and the components that may contribute prior reliability knowledge.")

col_system_1, col_system_2 = st.columns([1, 2])

with col_system_1:
    system_name = st.text_input(
        "System name",
        value="Bike",
        key="system_name_v15",
        on_change=reset_pathway_result,
    )

with col_system_2:
    st.markdown(
        """
Define the system boundary first. The component list is used directly when Bayesian prior knowledge is enabled.
"""
    )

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
        "function / notes": [
            "Carry structural load",
            "Transfer load to ground",
            "Transfer user power",
            "Control stopping distance",
            "Control steering input",
        ],
    }
)

df_components_input = st.data_editor(
    default_components,
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "include": st.column_config.CheckboxColumn("Consider"),
        "component": st.column_config.TextColumn("Component"),
        "function / notes": st.column_config.TextColumn("Function / notes"),
    },
    key="system_components_editor_v15",
    on_change=reset_pathway_result,
)

df_components = df_components_input[df_components_input["include"] == True].copy()
df_components = df_components.dropna(subset=["component"])
df_components["component"] = df_components["component"].astype(str).str.strip()
df_components = df_components[df_components["component"] != ""]

if len(df_components) == 0:
    st.warning("Add at least one component to define the system boundary.")


# =============================================================================
# 1. Pathway selector
# =============================================================================

section_header("1. Select the Verification Combination", "Activate the modules needed for the verification logic. The app builds the pathway automatically.")

st.markdown(
    "Use the switches below to define the calculation pathway. Changing a switch resets the generated result."
)

col_switch_1, col_switch_2, col_switch_3, col_switch_4, col_switch_5 = st.columns(5)

with col_switch_1:
    use_success_run = st.toggle(
        "Success-run / binomial",
        value=True,
        key="use_success_run_v15",
        on_change=reset_pathway_result,
    )

with col_switch_2:
    include_failures = st.toggle(
        "Include failures",
        value=False,
        key="include_failures_v15",
        on_change=reset_pathway_result,
    )

with col_switch_3:
    use_lifetime_ratio = st.toggle(
        "Lifetime ratio",
        value=False,
        key="use_lifetime_ratio_v15",
        on_change=reset_pathway_result,
    )

with col_switch_4:
    use_prior = st.toggle(
        "Bayesian prior",
        value=False,
        key="use_prior_v15",
        on_change=reset_pathway_result,
    )

with col_switch_5:
    use_mixed_plan = st.toggle(
        "Mixed plan",
        value=False,
        key="use_mixed_plan_v15",
        on_change=reset_pathway_result,
    )

st.subheader("Pathway modules")

card_cols = st.columns(5)

with card_cols[0]:
    make_module_card(
        "Success-run",
        use_success_run,
        "Uses product-test evidence to demonstrate reliability.",
    )

with card_cols[1]:
    make_module_card(
        "Failures",
        include_failures,
        "Adds observed failures to the binomial calculation.",
    )

with card_cols[2]:
    make_module_card(
        "Lifetime ratio",
        use_lifetime_ratio,
        "Converts test exposure into equivalent target-life exposure.",
    )

with card_cols[3]:
    make_module_card(
        "Bayesian prior",
        use_prior,
        "Combines prior component evidence with the product test.",
    )

with card_cols[4]:
    make_module_card(
        "Mixed plan",
        use_mixed_plan,
        "Allows several test groups in one verification plan.",
    )

active_modules = []
if use_success_run:
    active_modules.append("Success-run / binomial")
if include_failures:
    active_modules.append("Failures included")
else:
    active_modules.append("Zero failures")
if use_lifetime_ratio:
    active_modules.append("Lifetime-ratio / Weibayes")
else:
    active_modules.append("No lifetime ratio")
if use_prior:
    active_modules.append("Bayesian prior integration")
else:
    active_modules.append("No prior knowledge")
if use_mixed_plan:
    active_modules.append("Mixed plan")
else:
    active_modules.append("Single test group")

status_box("success", "<b>Active pathway:</b> " + " → ".join(active_modules))


# =============================================================================
# 2. Inputs as consistent guided tables
# =============================================================================

section_header("2. Inputs", "Use compact guided tables. Inactive inputs are disabled or ignored by the calculation.")

st.markdown(
    """
The input section is organized as tables. Values that are not relevant to the selected pathway are shown as disabled / greyed out.
"""
)

# Core input table
# Keep this compact: one editable table and no duplicate display table below it.
target_input_rows = [
    {
        "Input": "Reliability target R",
        "Value": 0.90,
        "Enabled": True,
        "Comment": "Reliability to be demonstrated.",
    },
    {
        "Input": "Confidence / credibility C",
        "Value": 0.90,
        "Enabled": True,
        "Comment": "Confidence level or Bayesian credibility level.",
    },
    {
        "Input": "Weibull beta",
        "Value": 2.00,
        "Enabled": use_lifetime_ratio,
        "Comment": "Used only when lifetime ratio is active.",
    },
    {
        "Input": "Monte Carlo simulations",
        "Value": 25000,
        "Enabled": use_prior,
        "Comment": "Internal simulations used to propagate component priors.",
    },
    {
        "Input": "Maximum product-level ESS",
        "Value": 100.0,
        "Enabled": use_prior,
        "Comment": "Caps the strength of the propagated product prior.",
    },
]

df_core_inputs_default = pd.DataFrame(target_input_rows)

st.subheader("Core verification inputs")

df_core_inputs = st.data_editor(
    df_core_inputs_default,
    hide_index=True,
    use_container_width=True,
    disabled=["Input", "Enabled", "Comment"],
    column_config={
        "Input": st.column_config.TextColumn("Input"),
        "Value": st.column_config.NumberColumn("Value", format="%.5f"),
        "Enabled": st.column_config.CheckboxColumn("Enabled"),
        "Comment": st.column_config.TextColumn("Comment"),
    },
    key="core_inputs_table_v16",
    on_change=reset_pathway_result,
)

# Extract core inputs
def get_input_value(df, input_name, default):
    rows = df[df["Input"] == input_name]
    if len(rows) == 0:
        return default
    value = pd.to_numeric(rows.iloc[0]["Value"], errors="coerce")
    if not np.isfinite(value):
        return default
    return float(value)

reliability_target = float(np.clip(get_input_value(df_core_inputs, "Reliability target R", 0.90), 0.001, 0.999999))
confidence = float(np.clip(get_input_value(df_core_inputs, "Confidence / credibility C", 0.90), 0.50, 0.999))
weibull_beta = float(np.clip(get_input_value(df_core_inputs, "Weibull beta", 2.0), 0.1, 20.0)) if use_lifetime_ratio else 1.0
mc_samples_prior = int(get_input_value(df_core_inputs, "Monte Carlo simulations", 25000)) if use_prior else 25000
product_prior_ess_cap = float(get_input_value(df_core_inputs, "Maximum product-level ESS", 100.0)) if use_prior else 100.0

if use_lifetime_ratio:
    status_box("success", "<b>Lifetime ratio active:</b> the lifetime-ratio column below is enabled and highlighted.")
else:
    soft_note("Lifetime ratio inactive", "Lifetime ratio is fixed to 1.0 and ignored by the calculation.")

# Component prior table
if use_prior:
    st.subheader(f"Component prior reliability knowledge for {system_name}")

    default_prior_rows = []

    for component in df_components["component"].tolist():
        default_prior_rows.append(
            {
                "include": True,
                "component": component,
                "supported_reliability": 0.90,
                "ESS": 10.0,
                "source / comment": "Enter evidence source",
            }
        )

    if len(default_prior_rows) == 0:
        default_prior_rows = [
            {
                "include": True,
                "component": "Component 1",
                "supported_reliability": 0.90,
                "ESS": 10.0,
                "source / comment": "Enter evidence source",
            }
        ]

    df_prior_default = pd.DataFrame(default_prior_rows)

    df_prior_input = st.data_editor(
        df_prior_default,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "include": st.column_config.CheckboxColumn("Use in prior"),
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
        key="component_prior_knowledge_editor_v16",
        on_change=reset_pathway_result,
    )
else:
    df_prior_input = pd.DataFrame()

# Exposure unit selection
exposure_unit = st.selectbox(
    "Exposure unit",
    options=["Duration", "Cycles"],
    index=0,
    help="Choose whether the exposure is expressed as time/duration or number of cycles.",
    key="exposure_unit_v17",
    on_change=reset_pathway_result,
)

# Guided verification plan input.
# The raw testing-plan table remains hidden: the user only sees this compact guided table.
st.subheader("Verification plan inputs")

if use_mixed_plan:
    if use_lifetime_ratio:
        default_plan_rows = [
            {
                "include": True,
                "test_group": "100% target exposure",
                "number_of_samples": 10,
                "target_exposure": 1000.0,
                "lifetime_ratio": 1.0,
                "failures": 0,
                "notes": "Target exposure test",
            },
            {
                "include": True,
                "test_group": "200% target exposure",
                "number_of_samples": 3,
                "target_exposure": 1000.0,
                "lifetime_ratio": 2.0,
                "failures": 0,
                "notes": "Double exposure test",
            },
        ]
    else:
        default_plan_rows = [
            {
                "include": True,
                "test_group": "Group 1",
                "number_of_samples": 10,
                "target_exposure": 1000.0,
                "lifetime_ratio": 1.0,
                "failures": 0,
                "notes": "Group 1",
            },
            {
                "include": True,
                "test_group": "Group 2",
                "number_of_samples": 12,
                "target_exposure": 1000.0,
                "lifetime_ratio": 1.0,
                "failures": 0,
                "notes": "Group 2",
            },
        ]
else:
    default_plan_rows = [
        {
            "include": True,
            "test_group": "Single group",
            "number_of_samples": 22,
            "target_exposure": 1000.0,
            "lifetime_ratio": 1.0,
            "failures": 0,
            "notes": "Single verification group",
        }
    ]

df_plan_default = pd.DataFrame(default_plan_rows)

# Keep a consistent compact table.
# Lifetime ratio is editable only when active.
# Failures are editable only when active.
plan_disabled_columns = []
if not use_lifetime_ratio:
    plan_disabled_columns.append("lifetime_ratio")
if not include_failures:
    plan_disabled_columns.append("failures")

lifetime_ratio_label = "🟩 Lifetime ratio" if use_lifetime_ratio else "Lifetime ratio"

df_plan_input = st.data_editor(
    df_plan_default,
    num_rows="dynamic",
    hide_index=True,
    use_container_width=True,
    disabled=plan_disabled_columns,
    column_config={
        "include": st.column_config.CheckboxColumn("Include"),
        "test_group": st.column_config.TextColumn("Test group"),
        "number_of_samples": st.column_config.NumberColumn(
            "Number of samples",
            min_value=0,
            max_value=100000,
            step=1,
        ),
        "target_exposure": st.column_config.NumberColumn(
            f"Target {exposure_unit.lower()}",
            min_value=0.001,
            max_value=1_000_000_000.0,
            step=100.0,
            format="%.2f",
            help=f"Target exposure expressed in {exposure_unit.lower()}.",
        ),
        "lifetime_ratio": st.column_config.NumberColumn(
            lifetime_ratio_label,
            min_value=0.001,
            max_value=1000.0,
            step=0.1,
            format="%.3f",
            help="Editable when lifetime ratio is active. Test exposure = target exposure × lifetime ratio.",
        ),
        "failures": st.column_config.NumberColumn(
            "Failures",
            min_value=0,
            max_value=100000,
            step=1,
            help="Editable only if failures are included.",
        ),
        "notes": st.column_config.TextColumn("Notes"),
    },
    key="verification_plan_inputs_table_v16",
    on_change=reset_pathway_result,
)

# Post-process guided table so disabled columns are applied.
if not include_failures:
    df_plan_input["failures"] = 0

if not use_lifetime_ratio:
    df_plan_input["lifetime_ratio"] = 1.0

# Test exposure is calculated, not edited.
df_plan_input["test_exposure"] = (
    pd.to_numeric(df_plan_input["target_exposure"], errors="coerce")
    * pd.to_numeric(df_plan_input["lifetime_ratio"], errors="coerce")
)

if use_lifetime_ratio:
    st.caption("The green-marked lifetime-ratio column is active. Test exposure is calculated as target exposure × lifetime ratio.")
else:
    st.caption("Lifetime ratio is inactive. The column is greyed out and fixed to 1.0.")

# Small calculated preview; this replaces the hidden raw test table and avoids clutter.
with st.expander("Show calculated exposure preview", expanded=False):
    preview_cols = [
        "test_group",
        "number_of_samples",
        "target_exposure",
        "lifetime_ratio",
        "test_exposure",
        "failures",
    ]
    st.dataframe(
        df_plan_input[preview_cols].style.format(
            {
                "number_of_samples": "{:.0f}",
                "target_exposure": "{:.2f}",
                "lifetime_ratio": "{:.3f}",
                "test_exposure": "{:.2f}",
                "failures": "{:.0f}",
            }
        ),
        use_container_width=True,
    )

generate_result = st.button(
    "Generate verification result",
    type="primary",
)


# =============================================================================
# 3. Compute result after button
# =============================================================================

if generate_result:
    df_plan = df_plan_input[df_plan_input["include"] == True].copy()

    if not include_failures:
        df_plan["failures"] = 0

    if not use_lifetime_ratio:
        df_plan["test_exposure"] = df_plan["target_exposure"]
        df_plan["lifetime_ratio"] = 1.0

    for col in ["number_of_samples", "target_exposure", "test_exposure", "failures"]:
        df_plan[col] = pd.to_numeric(df_plan[col], errors="coerce")

    df_plan = df_plan.dropna(
        subset=["number_of_samples", "target_exposure", "test_exposure", "failures"]
    )

    df_plan = df_plan[
        (df_plan["number_of_samples"] > 0)
        & (df_plan["target_exposure"] > 0)
        & (df_plan["test_exposure"] > 0)
        & (df_plan["failures"] >= 0)
    ].copy()

    if len(df_plan) == 0:
        st.error("Enter at least one valid verification row.")
        st.stop()

    df_calc = compute_plan_exposure(
        df_plan,
        use_lifetime_ratio=use_lifetime_ratio,
        weibull_beta=weibull_beta,
    )

    total_physical_samples = int(df_calc["number_of_samples"].sum())
    total_failures = int(df_calc["failures"].sum())
    total_successes = max(0, total_physical_samples - total_failures)
    total_equivalent_tests = float(df_calc["total_equivalent_exposure"].sum())

    if use_lifetime_ratio:
        if total_failures == 0:
            test_only_demonstrated_reliability = zero_failure_lower_bound(
                total_equivalent_tests,
                confidence,
            )
            test_only_confidence_at_target = zero_failure_confidence_at_target(
                total_equivalent_tests,
                reliability_target,
            )
        else:
            equivalent_successes = max(0.0, total_equivalent_tests - total_failures)
            test_only_demonstrated_reliability = float(
                beta_dist.ppf(
                    1.0 - confidence,
                    equivalent_successes,
                    total_failures + 1.0,
                )
            )
            test_only_confidence_at_target = np.nan
    else:
        test_only_demonstrated_reliability = binomial_lower_bound(
            total_successes,
            total_failures,
            confidence,
        )
        test_only_confidence_at_target = achieved_confidence_search(
            total_physical_samples,
            reliability_target,
            total_failures,
        )

    required_n_zero_failure = required_zero_failure_samples(
        reliability_target,
        confidence,
    )

    required_n_with_failures = required_samples_binomial_search(
        reliability_target,
        confidence,
        total_failures,
    )

    weighted_average_exposure = (
        (df_calc["number_of_samples"] * df_calc["test_exposure"]).sum()
        / df_calc["number_of_samples"].sum()
    )

    max_test_exposure = float(df_calc["test_exposure"].max())
    min_test_exposure = float(df_calc["test_exposure"].min())

    # Component-based product prior
    if use_prior:
        df_prior = df_prior_input[df_prior_input["include"] == True].copy()

        df_prior["supported_reliability"] = pd.to_numeric(
            df_prior["supported_reliability"],
            errors="coerce",
        )
        df_prior["ESS"] = pd.to_numeric(df_prior["ESS"], errors="coerce")

        df_prior = df_prior.dropna(subset=["component", "supported_reliability", "ESS"])
        df_prior = df_prior[
            (df_prior["supported_reliability"] > 0)
            & (df_prior["supported_reliability"] < 1)
            & (df_prior["ESS"] > 0)
        ].copy()

        if len(df_prior) == 0:
            st.error("Prior integration is active. Enter at least one valid component prior row.")
            st.stop()

        df_prior["alpha"] = df_prior["supported_reliability"] * df_prior["ESS"]
        df_prior["beta"] = (1.0 - df_prior["supported_reliability"]) * df_prior["ESS"]

        rng = np.random.default_rng(42)
        component_samples = []

        for _, row in df_prior.iterrows():
            component_samples.append(
                rng.beta(
                    row["alpha"],
                    row["beta"],
                    size=int(mc_samples_prior),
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

        product_prior_ess = min(product_ess_raw, product_prior_ess_cap)

        alpha_prior, beta_prior = beta_from_mean_ess(
            product_prior_mean,
            product_prior_ess,
        )

        if use_lifetime_ratio:
            equivalent_successes = max(0.0, total_equivalent_tests - total_failures)
            alpha_post, beta_post = posterior_beta(
                alpha_prior,
                beta_prior,
                equivalent_successes,
                total_failures,
            )
        else:
            alpha_post, beta_post = posterior_beta(
                alpha_prior,
                beta_prior,
                total_successes,
                total_failures,
            )

        posterior_mean = alpha_post / (alpha_post + beta_post)
        posterior_lower = float(beta_dist.ppf(1.0 - confidence, alpha_post, beta_post))
        posterior_confidence_at_target = float(
            1.0 - beta_dist.cdf(reliability_target, alpha_post, beta_post)
        )
    else:
        df_prior = pd.DataFrame()
        product_prior_samples = np.array([])
        product_prior_mean = np.nan
        product_prior_ess = np.nan
        product_ess_raw = np.nan
        alpha_prior = np.nan
        beta_prior = np.nan
        alpha_post = np.nan
        beta_post = np.nan
        posterior_mean = np.nan
        posterior_lower = np.nan
        posterior_confidence_at_target = np.nan

    st.session_state["last_verification_result"] = {
        "system_name": system_name,
        "active_modules": active_modules,
        "exposure_unit": exposure_unit,
        "df_components": df_components,
        "df_prior": df_prior,
        "product_prior_samples": product_prior_samples,
        "df_calc": df_calc,
        "total_physical_samples": total_physical_samples,
        "total_failures": total_failures,
        "total_successes": total_successes,
        "total_equivalent_tests": total_equivalent_tests,
        "test_only_demonstrated_reliability": test_only_demonstrated_reliability,
        "test_only_confidence_at_target": test_only_confidence_at_target,
        "required_n_zero_failure": required_n_zero_failure,
        "required_n_with_failures": required_n_with_failures,
        "weighted_average_exposure": weighted_average_exposure,
        "max_test_exposure": max_test_exposure,
        "min_test_exposure": min_test_exposure,
        "include_failures": include_failures,
        "use_lifetime_ratio": use_lifetime_ratio,
        "use_prior": use_prior,
        "use_mixed_plan": use_mixed_plan,
        "weibull_beta": weibull_beta,
        "reliability_target": reliability_target,
        "confidence": confidence,
        "product_prior_mean": product_prior_mean,
        "product_prior_ess": product_prior_ess,
        "product_ess_raw": product_ess_raw,
        "alpha_prior": alpha_prior,
        "beta_prior": beta_prior,
        "alpha_post": alpha_post,
        "beta_post": beta_post,
        "posterior_mean": posterior_mean,
        "posterior_lower": posterior_lower,
        "posterior_confidence_at_target": posterior_confidence_at_target,
    }


# =============================================================================
# 4. Verification Result in tabs
# =============================================================================

result = st.session_state.get("last_verification_result")

if result is None:
    st.info("Fill the input tables, then click **Generate verification result**.")
else:
    section_header("3. Verification Result", "Review the final reliability result first, then inspect details and charts.")

    result_tab_names = ["Summary", "Plan detail", "Reliability curves"]

    if result["use_lifetime_ratio"]:
        result_tab_names.append("Lifetime ratio")

    if result["use_prior"]:
        result_tab_names.append("Prior knowledge")

    result_tab_names.append("Store & compare")

    result_tabs = st.tabs(result_tab_names)
    result_tab = dict(zip(result_tab_names, result_tabs))

    with result_tab["Summary"]:
        st.subheader(result["system_name"])
        st.success("Active pathway: " + " → ".join(result["active_modules"]))

        # Show the final reliability result first.
        # If Bayesian prior is active, this means the Bayesian posterior lower bound.
        make_final_result_cards(result)

        st.plotly_chart(
            make_result_bar_chart(
                result["test_only_demonstrated_reliability"],
                result["posterior_lower"],
                result["reliability_target"],
                result["use_prior"],
            ),
            use_container_width=True,
        )

        exposure_unit_label = result["exposure_unit"].lower()

        summary_rows = [
            ("System", result["system_name"]),
            ("Physical samples", f"{result['total_physical_samples']:.0f}"),
            ("Failures", f"{result['total_failures']:.0f}"),
            ("Successes", f"{result['total_successes']:.0f}"),
            ("Equivalent target-life tests", f"{result['total_equivalent_tests']:.3f}"),
            ("Reliability target R", format_pct(result["reliability_target"], 2)),
            ("Confidence target C", format_pct(result["confidence"], 2)),
            ("Test-only demonstrated reliability", format_pct(result["test_only_demonstrated_reliability"], 4)),
            ("Test-only confidence at target", format_pct(result["test_only_confidence_at_target"], 4)),
            (f"Weighted average test {exposure_unit_label}", f"{result['weighted_average_exposure']:.2f}"),
            (f"Minimum test {exposure_unit_label}", f"{result['min_test_exposure']:.2f}"),
            (f"Maximum test {exposure_unit_label}", f"{result['max_test_exposure']:.2f}"),
            ("Required n, zero-failure reference", f"{result['required_n_zero_failure']:.0f}" if np.isfinite(result["required_n_zero_failure"]) else "n/a"),
            ("Required n with observed failures", f"{result['required_n_with_failures']:.0f}" if np.isfinite(result["required_n_with_failures"]) else "n/a"),
        ]

        if result["use_prior"]:
            summary_rows.extend(
                [
                    ("Product prior mean", format_pct(result["product_prior_mean"], 4)),
                    ("Product prior ESS used", f"{result['product_prior_ess']:.3f}"),
                    ("Raw fitted product ESS", f"{result['product_ess_raw']:.3f}"),
                    ("Posterior mean", format_pct(result["posterior_mean"], 4)),
                    ("Posterior lower bound", format_pct(result["posterior_lower"], 4)),
                    ("Posterior confidence at target", format_pct(result["posterior_confidence_at_target"], 4)),
                ]
            )

        summary_df = pd.DataFrame(summary_rows, columns=["Metric", "Result"])

        with st.expander("Show detailed verification result table", expanded=False):
            st.dataframe(summary_df, use_container_width=True)

    with result_tab["Plan detail"]:
        st.subheader("System components")
        st.dataframe(result["df_components"], use_container_width=True)

        st.subheader("Calculated verification plan")
        st.dataframe(
            result["df_calc"].style.format(
                {
                    "number_of_samples": "{:.0f}",
                    "target_exposure": "{:.2f}",
                    "test_exposure": "{:.2f}",
                    "failures": "{:.0f}",
                    "lifetime_ratio": "{:.3f}",
                    "equivalent_exposure_per_sample": "{:.3f}",
                    "total_equivalent_exposure": "{:.3f}",
                }
            ),
            use_container_width=True,
        )

    with result_tab["Reliability curves"]:
        st.subheader("Demonstrated reliability vs sample count")

        st.markdown(
            """
The chart shows demonstrated reliability `R` on the y-axis and sample count on the x-axis.

If lifetime ratio is active, the x-axis uses **equivalent target-life tests**.
The marker indicates the current design test.
"""
        )

        design_x = result["total_equivalent_tests"] if result["use_lifetime_ratio"] else result["total_physical_samples"]

        st.plotly_chart(
            make_reliability_vs_samples_chart(
                result["reliability_target"],
                result["confidence"],
                design_x,
                result["test_only_demonstrated_reliability"],
                result["total_failures"],
                result["use_lifetime_ratio"],
            ),
            use_container_width=True,
        )

    if result["use_lifetime_ratio"]:
        with result_tab["Lifetime ratio"]:
            st.subheader("Visual impact of lifetime ratio")

            selected_ratio = float(result["df_calc"]["lifetime_ratio"].max())
            equivalent_per_sample = selected_ratio ** result["weibull_beta"]

            col_lr1, col_lr2, col_lr3 = st.columns(3)
            col_lr1.metric("Max lifetime ratio", f"{selected_ratio:.2f}x")
            col_lr2.metric("Weibull beta", f"{result['weibull_beta']:.2f}")
            col_lr3.metric("Equivalent tests per sample", f"{equivalent_per_sample:.2f}")

            st.plotly_chart(
                make_lifetime_ratio_chart(selected_ratio, result["weibull_beta"]),
                use_container_width=True,
            )

            st.info(
                f"At a lifetime ratio of {selected_ratio:.2f}x and beta = {result['weibull_beta']:.2f}, "
                f"one physical sample counts as {equivalent_per_sample:.2f} equivalent target-life tests."
            )

    if result["use_prior"]:
        with result_tab["Prior knowledge"]:
            st.subheader("Component prior reliability knowledge")

            st.dataframe(
                result["df_prior"].style.format(
                    {
                        "supported_reliability": "{:.5f}",
                        "ESS": "{:.2f}",
                        "alpha": "{:.5f}",
                        "beta": "{:.5f}",
                    }
                ),
                use_container_width=True,
            )

            col_prior_chart_1, col_prior_chart_2 = st.columns(2)

            with col_prior_chart_1:
                st.plotly_chart(
                    make_component_prior_chart(result["df_prior"]),
                    use_container_width=True,
                )

            with col_prior_chart_2:
                st.plotly_chart(
                    make_prior_posterior_chart(
                        result["alpha_prior"],
                        result["beta_prior"],
                        result["alpha_post"],
                        result["beta_post"],
                        result["reliability_target"],
                        result["confidence"],
                    ),
                    use_container_width=True,
                )

            if result["posterior_confidence_at_target"] >= result["confidence"]:
                st.success(
                    f"The Bayesian posterior supports R ≥ {format_pct(result['reliability_target'], 2)} "
                    f"with {format_pct(result['posterior_confidence_at_target'], 2)} credibility."
                )
            else:
                st.warning(
                    f"The Bayesian posterior gives {format_pct(result['posterior_confidence_at_target'], 2)} credibility "
                    f"that R ≥ {format_pct(result['reliability_target'], 2)}, below the target credibility "
                    f"{format_pct(result['confidence'], 2)}."
                )

    with result_tab["Store & compare"]:
        st.subheader("Store and compare results")

        st.markdown("The main comparison uses the final reliability result. Detailed tables are available inside expanders.")

        final_label, final_r, confidence_label, final_c = final_reliability_metric(result)

        col_current_1, col_current_2, col_current_3, col_current_4 = st.columns(4)
        col_current_1.metric("Current final reliability", format_pct(final_r, 2))
        col_current_2.metric("Current final confidence", format_pct(final_c, 2))
        col_current_3.metric("Physical samples", f"{result['total_physical_samples']:.0f}")
        col_current_4.metric("Equivalent tests", f"{result['total_equivalent_tests']:.2f}")

        col_store_1, col_store_2, col_store_3 = st.columns([1.1, 0.9, 2.2])

        with col_store_1:
            plan_name = st.text_input(
                "Plan name",
                value=f"Plan {len(st.session_state['stored_pathway_results']) + 1}",
                key="pathway_plan_name_v18",
                label_visibility="visible",
            )

        with col_store_2:
            st.write("")
            st.write("")
            store_clicked = st.button(
                "💾 Store result",
                type="primary",
                use_container_width=True,
            )

        with col_store_3:
            st.caption(
                "Stores the current final reliability, confidence, sample count, equivalent exposure, and pathway."
            )

        if store_clicked:
            stored_row = {
                "Plan name": plan_name,
                "System": result["system_name"],
                "Pathway": " → ".join(result["active_modules"]),
                "Exposure unit": result["exposure_unit"],
                "Final reliability label": final_label,
                "Final reliability": final_r,
                "Final confidence label": confidence_label,
                "Final confidence": final_c,
                "Physical samples": result["total_physical_samples"],
                "Equivalent tests": result["total_equivalent_tests"],
                "Failures": result["total_failures"],
                "Reliability target": result["reliability_target"],
                "Confidence target": result["confidence"],
                "Min exposure": result["min_test_exposure"],
                "Max exposure": result["max_test_exposure"],
                "Weighted avg exposure": result["weighted_average_exposure"],
                "Weibull beta": result["weibull_beta"] if result["use_lifetime_ratio"] else np.nan,
                "Test-only demonstrated reliability": result["test_only_demonstrated_reliability"],
                "Test-only confidence at target": result["test_only_confidence_at_target"],
                "Prior used": result["use_prior"],
                "Product prior mean": result["product_prior_mean"],
                "Product prior ESS": result["product_prior_ess"],
                "Posterior mean": result["posterior_mean"],
                "Posterior lower bound": result["posterior_lower"],
                "Posterior confidence at target": result["posterior_confidence_at_target"],
            }

            st.session_state["stored_pathway_results"].append(stored_row)
            st.success(f"Stored verification result: {plan_name}")

        if len(st.session_state["stored_pathway_results"]) > 0:
            df_stored = pd.DataFrame(st.session_state["stored_pathway_results"])

            st.subheader("Stored results comparison")

            compact_cols = [
                "Plan name",
                "Final reliability label",
                "Final reliability",
                "Final confidence",
                "Physical samples",
                "Equivalent tests",
                "Max exposure",
                "Prior used",
            ]

            available_compact_cols = [c for c in compact_cols if c in df_stored.columns]

            st.dataframe(
                df_stored[available_compact_cols].style.format(
                    {
                        "Final reliability": "{:.5f}",
                        "Final confidence": "{:.5f}",
                        "Physical samples": "{:.0f}",
                        "Equivalent tests": "{:.3f}",
                        "Max exposure": "{:.2f}",
                    }
                ),
                use_container_width=True,
            )

            fig_compare = go.Figure()

            fig_compare.add_trace(
                go.Bar(
                    x=df_stored["Plan name"],
                    y=df_stored["Final reliability"],
                    name="Final reliability",
                    text=[format_pct(v, 1) for v in df_stored["Final reliability"]],
                    textposition="auto",
                )
            )

            fig_compare.add_hline(
                y=result["reliability_target"],
                line_dash="dash",
                annotation_text="Current reliability target",
                annotation_position="bottom right",
            )

            fig_compare.update_layout(
                title="Stored plan comparison: final reliability",
                xaxis_title="Plan",
                yaxis_title="Reliability",
                yaxis=dict(range=[0, 1], tickformat=".0%"),
                height=520,
            )

            st.plotly_chart(fig_compare, use_container_width=True)

            with st.expander("Show full stored result table", expanded=False):
                st.dataframe(
                    df_stored.style.format(
                        {
                            "Final reliability": "{:.5f}",
                            "Final confidence": "{:.5f}",
                            "Physical samples": "{:.0f}",
                            "Equivalent tests": "{:.3f}",
                            "Failures": "{:.0f}",
                            "Reliability target": "{:.5f}",
                            "Confidence target": "{:.5f}",
                            "Min exposure": "{:.2f}",
                            "Max exposure": "{:.2f}",
                            "Weighted avg exposure": "{:.2f}",
                            "Weibull beta": "{:.3f}",
                            "Test-only demonstrated reliability": "{:.5f}",
                            "Test-only confidence at target": "{:.5f}",
                            "Product prior mean": "{:.5f}",
                            "Product prior ESS": "{:.3f}",
                            "Posterior mean": "{:.5f}",
                            "Posterior lower bound": "{:.5f}",
                            "Posterior confidence at target": "{:.5f}",
                        }
                    ),
                    use_container_width=True,
                )

            st.download_button(
                "Download stored plans as CSV",
                data=df_stored.to_csv(index=False),
                file_name="stored_reliability_verification_results.csv",
                mime="text/csv",
            )

            if st.button("Clear stored plans"):
                st.session_state["stored_pathway_results"] = []
                st.rerun()
        else:
            st.info("No stored plans yet.")
