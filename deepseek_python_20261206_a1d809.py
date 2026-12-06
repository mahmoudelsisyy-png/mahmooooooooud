"""
STATLAB — Advanced Statistics & Probability Analyzer
=====================================================
Single-file Streamlit application.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import re
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

try:
    from fpdf import FPDF
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════
# Page config + styles
# ═══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="STATLAB · Statistics & Probability",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

GLOBAL_CSS = """
<style>
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
    .hero {
        background: linear-gradient(135deg, #1e3a8a 0%, #0891b2 100%);
        padding: 2.2rem 2rem; border-radius: 16px; color: #fff;
        margin-bottom: 1.5rem; box-shadow: 0 10px 25px -5px rgba(30,58,138,0.35);
    }
    .hero h1 { color: #fff; margin: 0; font-size: 2.2rem; letter-spacing: -0.5px; }
    .hero p  { color: #cbd5e1; font-size: 1.05rem; margin: 0.4rem 0 0 0; }
    div[data-testid="stMetric"] {
        background: #ffffff; padding: 0.9rem 1rem;
        border-radius: 12px; border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    div[data-testid="stMetricLabel"] { font-weight: 600; color: #475569; font-size: 0.85rem; }
    div[data-testid="stMetricValue"] { color: #0f172a; font-weight: 700; }
    .section-header {
        color: #0f172a; font-weight: 700; font-size: 1.25rem;
        margin: 1.5rem 0 0.8rem 0; padding-bottom: 0.4rem;
        border-bottom: 2px solid #0891b2;
    }
    .result-box { background: #ecfeff; border-left: 4px solid #0891b2;
        padding: 1rem 1.25rem; border-radius: 8px; margin: 1rem 0; color: #0f172a; }
    .result-box-green { background: #f0fdf4; border-left: 4px solid #16a34a;
        padding: 1rem 1.25rem; border-radius: 8px; margin: 1rem 0; color: #0f172a; }
    .result-box-red { background: #fef2f2; border-left: 4px solid #dc2626;
        padding: 1rem 1.25rem; border-radius: 8px; margin: 1rem 0; color: #0f172a; }
    #MainMenu, footer { visibility: hidden; }
    .stDeployButton { display: none; }
</style>
"""
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

COLOR_PRIMARY = "#0891b2"
COLOR_DANGER  = "#dc2626"
COLOR_SUCCESS = "#16a34a"


def hero(title, subtitle):
    return f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>'


def result_box(html, kind="info"):
    cls = {"info": "result-box", "success": "result-box-green",
           "error": "result-box-red"}.get(kind, "result-box")
    return f'<div class="{cls}">{html}</div>'


# ═══════════════════════════════════════════════════════════════════
# Parsing + formatting helpers
# ═══════════════════════════════════════════════════════════════════
def parse_numbers(text):
    if text is None:
        return np.array([], dtype=float)
    if isinstance(text, np.ndarray):
        return text.astype(float)
    if isinstance(text, (list, tuple)):
        return np.array(text, dtype=float)
    text = str(text).strip()
    if not text:
        return np.array([], dtype=float)
    cleaned = re.sub(r"[;\t\n\r]+", ",", text)
    parts = re.split(r"[,\s]+", cleaned)
    nums = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        try:
            nums.append(float(p))
        except ValueError:
            raise ValueError(f"Invalid numeric value: '{p}'")
    return np.array(nums, dtype=float)


def parse_table(text):
    if not text or not text.strip():
        return np.array([[]])
    rows = []
    for line in text.strip().splitlines():
        line = line.strip()
        if line:
            rows.append(parse_numbers(line))
    if not rows:
        return np.array([[]])
    ncols = max(len(r) for r in rows)
    out = np.full((len(rows), ncols), np.nan)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def format_number(x, digits=4):
    if x is None:
        return "N/A"
    if isinstance(x, (list, tuple, np.ndarray)):
        return ", ".join(format_number(v, digits) for v in x)
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return str(x)
    if np.isnan(xf):
        return "NaN"
    if np.isinf(xf):
        return "∞" if xf > 0 else "−∞"
    if xf == 0:
        return "0"
    if abs(xf) >= 1e6 or abs(xf) < 1e-3:
        return f"{xf:.{digits}e}"
    return f"{xf:.{digits}f}"


def format_p(p):
    if p is None:
        return "N/A"
    try:
        pf = float(p)
    except (TypeError, ValueError):
        return str(p)
    if np.isnan(pf):
        return "NaN"
    return "< 0.0001" if pf < 0.0001 else f"{pf:.4f}"


# ═══════════════════════════════════════════════════════════════════
# Validation helpers
# ═══════════════════════════════════════════════════════════════════
def _clean(arr):
    try:
        a = np.asarray(arr, dtype=float)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Could not convert to numbers ({e}).")
    a = a[np.isfinite(a)]
    if a.size == 0:
        raise ValueError("No valid numeric values.")
    return a


def _pos(x, name):
    try:
        xf = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not np.isfinite(xf) or xf <= 0:
        raise ValueError(f"{name} must be > 0.")
    return xf


def _prob(p, name="p"):
    try:
        pf = float(p)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not 0 <= pf <= 1:
        raise ValueError(f"{name} must be in [0, 1].")
    return pf


# ═══════════════════════════════════════════════════════════════════
# Statistical calculators (SciPy-verified)
# ═══════════════════════════════════════════════════════════════════
def descriptive_stats(data):
    arr = _clean(data)
    n = len(arr)
    values, counts = np.unique(arr, return_counts=True)
    max_c = counts.max()
    modes = values[counts == max_c]
    is_multi = len(modes) > 1
    mode_val = modes.tolist() if is_multi else float(modes[0])
    q1, q2, q3 = np.percentile(arr, [25, 50, 75])
    iqr = float(q3 - q1)
    lo_f, hi_f = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
    outs = arr[(arr < lo_f) | (arr > hi_f)].tolist()
    mean_v = float(np.mean(arr))
    std_s = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return dict(
        n=n, mean=mean_v, median=float(np.median(arr)), mode=mode_val,
        is_multi=is_multi,
        var_s=float(np.var(arr, ddof=1)) if n > 1 else 0.0, std_s=std_s,
        var_p=float(np.var(arr, ddof=0)), std_p=float(np.std(arr, ddof=0)),
        min=float(arr.min()), max=float(arr.max()),
        data_range=float(arr.max() - arr.min()),
        q1=float(q1), q2=float(q2), q3=float(q3), iqr=iqr,
        skew=float(stats.skew(arr)) if n > 2 else 0.0,
        kurt=float(stats.kurtosis(arr)) if n > 3 else 0.0,
        cv=float(std_s / mean_v) if mean_v != 0 else None,
        sem=float(std_s / np.sqrt(n)) if n > 1 else None,
        outliers=outs, lo_fence=lo_f, hi_fence=hi_f, total=float(np.sum(arr)),
    )


def one_sample_t_from_data(data, mu0):
    arr = _clean(data)
    if len(arr) < 2:
        raise ValueError("Need at least 2 values.")
    t, p = stats.ttest_1samp(arr, popmean=mu0)
    return dict(test_stat=float(t), p_value=float(p), df=len(arr) - 1,
                n=len(arr), xbar=float(np.mean(arr)),
                s=float(np.std(arr, ddof=1)), mu0=float(mu0))


def one_sample_t_from_stats(n, xbar, s, mu0):
    n = int(n)
    if n < 2:
        raise ValueError("n must be >= 2.")
    s = _pos(s, "s")
    df = n - 1
    t = (xbar - mu0) / (s / np.sqrt(n))
    p = 2.0 * float(stats.t.sf(abs(t), df=df))
    return dict(test_stat=float(t), p_value=p, df=df,
                n=n, xbar=float(xbar), s=s, mu0=float(mu0))


def one_sample_z_from_stats(n, xbar, sigma, mu0):
    n = int(n)
    if n < 1:
        raise ValueError("n must be >= 1.")
    sigma = _pos(sigma, "sigma")
    se = sigma / np.sqrt(n)
    z = (xbar - mu0) / se
    p = 2.0 * float(stats.norm.sf(abs(z)))
    return dict(test_stat=float(z), p_value=p, se=float(se),
                n=n, xbar=float(xbar), sigma=sigma, mu0=float(mu0))


def _two_sample_compute(n1, m1, s1, n2, m2, s2, equal_var):
    v1, v2 = s1**2 / n1, s2**2 / n2
    if v1 + v2 <= 0:
        raise ValueError("Both groups have zero variance.")
    if equal_var:
        df = float(n1 + n2 - 2)
        sp2 = ((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / df
        se = float(np.sqrt(sp2 * (1 / n1 + 1 / n2)))
    else:
        se = float(np.sqrt(v1 + v2))
        df = float((v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1)))
    t = (m1 - m2) / se
    p = 2.0 * float(stats.t.sf(abs(t), df=df))
    return dict(test_stat=float(t), p_value=p, df=df, se=se,
                n1=n1, n2=n2, m1=float(m1), m2=float(m2),
                s1=float(s1), s2=float(s2), equal_var=equal_var)


def two_sample_t_from_data(a, b, equal_var=False):
    a = _clean(a); b = _clean(b)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Each group needs at least 2 values.")
    return _two_sample_compute(
        len(a), float(np.mean(a)), float(np.std(a, ddof=1)),
        len(b), float(np.mean(b)), float(np.std(b, ddof=1)), equal_var)


def two_sample_t_from_stats(n1, m1, s1, n2, m2, s2, equal_var=False):
    n1, n2 = int(n1), int(n2)
    if n1 < 2 or n2 < 2:
        raise ValueError("n1 and n2 must be >= 2.")
    return _two_sample_compute(n1, m1, _pos(s1, "s1"),
                                n2, m2, _pos(s2, "s2"), equal_var)


def paired_t_from_data(a, b):
    a = _clean(a); b = _clean(b)
    if len(a) != len(b):
        raise ValueError(f"Lengths must match ({len(a)} vs {len(b)}).")
    if len(a) < 2:
        raise ValueError("Need at least 2 paired values.")
    t, p = stats.ttest_rel(a, b)
    diff = a - b
    return dict(test_stat=float(t), p_value=float(p), df=len(a) - 1,
                n=len(a), mean_diff=float(np.mean(diff)),
                sd_diff=float(np.std(diff, ddof=1)))


def one_prop_z(x, n, p0):
    n, x = int(n), int(x)
    if n <= 0 or not 0 <= x <= n:
        raise ValueError("Need 0 <= x <= n.")
    p0 = _prob(p0, "p0")
    if p0 in (0.0, 1.0):
        raise ValueError("p0 must be strictly between 0 and 1.")
    p_hat = x / n
    se = np.sqrt(p0 * (1 - p0) / n)
    z = (p_hat - p0) / se
    p = 2.0 * float(stats.norm.sf(abs(z)))
    return dict(test_stat=float(z), p_value=p, se=float(se),
                x=x, n=n, p0=p0, p_hat=float(p_hat))


def two_prop_z(x1, n1, x2, n2):
    n1, n2, x1, x2 = int(n1), int(n2), int(x1), int(x2)
    if n1 <= 0 or n2 <= 0:
        raise ValueError("n1, n2 must be > 0.")
    if not (0 <= x1 <= n1) or not (0 <= x2 <= n2):
        raise ValueError("Need 0 <= x_i <= n_i.")
    p1, p2 = x1 / n1, x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se = float(np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2)))
    if se == 0:
        raise ValueError("SE is zero (pooled proportion 0 or 1).")
    z = (p1 - p2) / se
    p = 2.0 * float(stats.norm.sf(abs(z)))
    return dict(test_stat=float(z), p_value=p, se=se,
                x1=x1, n1=n1, x2=x2, n2=n2,
                p1=float(p1), p2=float(p2), p_pool=float(p_pool))


def chi2_gof(observed, expected=None):
    obs = np.asarray(observed, dtype=float).ravel()
    obs = obs[np.isfinite(obs)]
    if len(obs) < 2:
        raise ValueError("Need at least 2 categories.")
    if np.any(obs < 0):
        raise ValueError("Frequencies must be >= 0.")
    if obs.sum() <= 0:
        raise ValueError("Total must be > 0.")
    if expected is None:
        exp = np.full_like(obs, obs.sum() / len(obs))
    else:
        exp = np.asarray(expected, dtype=float).ravel()
        if len(exp) != len(obs):
            raise ValueError("Lengths must match.")
        if np.any(exp <= 0):
            raise ValueError("Expected must be > 0.")
    chi2, p = stats.chisquare(obs, exp)
    return dict(test_stat=float(chi2), p_value=float(p), df=len(obs) - 1,
                observed=obs.tolist(), expected=exp.tolist())


def chi2_independence(table):
    t = np.asarray(table, dtype=float)
    if t.ndim != 2 or t.shape[0] < 2 or t.shape[1] < 2:
        raise ValueError("Table must be at least 2x2.")
    if np.any(t < 0) or np.any(~np.isfinite(t)):
        raise ValueError("Invalid table values.")
    chi2, p, df, exp = stats.chi2_contingency(t)
    return dict(test_stat=float(chi2), p_value=float(p), df=int(df),
                expected=exp.tolist())


def chi2_variance_from_stats(n, s, sigma0, alpha=0.05):
    n = int(n)
    if n < 2:
        raise ValueError("n must be >= 2.")
    s = _pos(s, "s"); sigma0 = _pos(sigma0, "sigma0")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1).")
    df = n - 1
    chi2_stat = (n - 1) * s**2 / sigma0**2
    p_lo = float(stats.chi2.cdf(chi2_stat, df))
    p_hi = float(stats.chi2.sf(chi2_stat, df))
    p_value = min(2.0 * min(p_lo, p_hi), 1.0)
    return dict(
        test_stat=float(chi2_stat), p_value=p_value, df=df,
        crit_lo=float(stats.chi2.ppf(alpha / 2, df)),
        crit_hi=float(stats.chi2.ppf(1 - alpha / 2, df)),
        n=n, s=s, sigma0=sigma0, alpha=alpha,
    )


def one_way_anova(groups):
    cleaned = []
    for i, g in enumerate(groups):
        arr = _clean(g)
        if len(arr) < 2:
            raise ValueError(f"Group {i + 1} needs at least 2 values.")
        cleaned.append(arr)
    if len(cleaned) < 2:
        raise ValueError("Need at least 2 groups.")
    f, p = stats.f_oneway(*cleaned)
    df1 = len(cleaned) - 1
    df2 = sum(len(g) for g in cleaned) - len(cleaned)
    return dict(test_stat=float(f), p_value=float(p), df1=df1, df2=df2,
                k=len(cleaned))


# ─── Confidence Intervals ───
def ci_mean_z(xbar, sigma, n, conf=0.95):
    if not 0 < conf < 1:
        raise ValueError("conf must be in (0, 1).")
    n = int(n)
    if n < 1:
        raise ValueError("n must be >= 1.")
    sigma = _pos(sigma, "sigma")
    z = float(stats.norm.ppf(1 - (1 - conf) / 2))
    se = sigma / np.sqrt(n)
    m = z * se
    return dict(estimate=float(xbar), lo=float(xbar - m), hi=float(xbar + m),
                half=float(m), se=float(se), z=z,
                method="Z (sigma known)", conf=conf)


def ci_mean_t(xbar, s, n, conf=0.95):
    if not 0 < conf < 1:
        raise ValueError("conf must be in (0, 1).")
    n = int(n)
    if n < 2:
        raise ValueError("n must be >= 2.")
    s = _pos(s, "s")
    df = n - 1
    t = float(stats.t.ppf(1 - (1 - conf) / 2, df))
    se = s / np.sqrt(n)
    m = t * se
    return dict(estimate=float(xbar), lo=float(xbar - m), hi=float(xbar + m),
                half=float(m), se=float(se), t=t, df=df,
                method="t (sigma unknown)", conf=conf)


def ci_proportion_wald(x, n, conf=0.95):
    if not 0 < conf < 1:
        raise ValueError("conf must be in (0, 1).")
    n, x = int(n), int(x)
    if n <= 0 or not 0 <= x <= n:
        raise ValueError("Need 0 <= x <= n.")
    z = float(stats.norm.ppf(1 - (1 - conf) / 2))
    p_hat = x / n
    se = np.sqrt(p_hat * (1 - p_hat) / n)
    m = z * se
    return dict(estimate=float(p_hat),
                lo=float(max(0.0, p_hat - m)), hi=float(min(1.0, p_hat + m)),
                half=float(m), se=float(se), z=z,
                method="Wald (normal approx.)", x=x, n=n, conf=conf)


def ci_proportion_wilson(x, n, conf=0.95):
    if not 0 < conf < 1:
        raise ValueError("conf must be in (0, 1).")
    n, x = int(n), int(x)
    if n <= 0 or not 0 <= x <= n:
        raise ValueError("Need 0 <= x <= n.")
    z = float(stats.norm.ppf(1 - (1 - conf) / 2))
    z2 = z * z
    p_hat = x / n
    denom = 1 + z2 / n
    center = (p_hat + z2 / (2 * n)) / denom
    half = z * np.sqrt(p_hat * (1 - p_hat) / n + z2 / (4 * n * n)) / denom
    return dict(estimate=float(p_hat),
                lo=float(max(0.0, center - half)), hi=float(min(1.0, center + half)),
                center=float(center), half=float(half), z=z,
                method="Wilson score (recommended)", x=x, n=n, conf=conf)


def ci_variance(s, n, conf=0.95):
    if not 0 < conf < 1:
        raise ValueError("conf must be in (0, 1).")
    n = int(n)
    if n < 2:
        raise ValueError("n must be >= 2.")
    s = _pos(s, "s")
    df = n - 1
    var = s * s
    chi_lo = float(stats.chi2.ppf((1 - conf) / 2, df))
    chi_hi = float(stats.chi2.ppf(1 - (1 - conf) / 2, df))
    return dict(estimate=float(var),
                lo=float((n - 1) * var / chi_hi),
                hi=float((n - 1) * var / chi_lo),
                df=df, chi2_lo=chi_lo, chi2_hi=chi_hi,
                method="Chi-square (variance)", conf=conf)


def ci_diff_means_pooled(n1, m1, s1, n2, m2, s2, conf=0.95):
    if not 0 < conf < 1:
        raise ValueError("conf must be in (0, 1).")
    n1, n2 = int(n1), int(n2)
    if n1 < 2 or n2 < 2:
        raise ValueError("n1, n2 must be >= 2.")
    s1 = _pos(s1, "s1"); s2 = _pos(s2, "s2")
    df = n1 + n2 - 2
    sp2 = ((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / df
    se = np.sqrt(sp2 * (1 / n1 + 1 / n2))
    t = float(stats.t.ppf(1 - (1 - conf) / 2, df))
    m = t * se
    diff = m1 - m2
    return dict(estimate=float(diff), lo=float(diff - m), hi=float(diff + m),
                half=float(m), se=float(se), t=t, df=df,
                method="Pooled t (diff of means)", conf=conf)


def ci_diff_proportions(x1, n1, x2, n2, conf=0.95):
    if not 0 < conf < 1:
        raise ValueError("conf must be in (0, 1).")
    n1, n2, x1, x2 = int(n1), int(n2), int(x1), int(x2)
    if n1 <= 0 or n2 <= 0:
        raise ValueError("n1, n2 must be > 0.")
    if not (0 <= x1 <= n1) or not (0 <= x2 <= n2):
        raise ValueError("Need 0 <= x_i <= n_i.")
    p1, p2 = x1 / n1, x2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = float(stats.norm.ppf(1 - (1 - conf) / 2))
    m = z * se
    diff = p1 - p2
    return dict(estimate=float(diff), lo=float(diff - m), hi=float(diff + m),
                half=float(m), se=float(se), z=z,
                method="Z (diff of proportions)", conf=conf)


def linear_regression(x, y):
    x = _clean(x); y = _clean(y)
    if len(x) != len(y):
        raise ValueError(f"X and Y must be equal length ({len(x)} vs {len(y)}).")
    if len(x) < 3:
        raise ValueError("Need at least 3 pairs.")
    n = len(x)
    slope, intercept, r, p_slope, se_slope = stats.linregress(x, y)
    r_sq = r ** 2
    adj_r_sq = 1 - (1 - r_sq) * (n - 1) / (n - 2)
    y_pred = slope * x + intercept
    residuals = y - y_pred
    sse = float(np.sum(residuals ** 2))
    syx = float(np.sqrt(sse / (n - 2)))
    t_slope = float(slope / se_slope) if se_slope > 0 else float("inf")
    r_p, p_r = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    return dict(n=n, slope=float(slope), intercept=float(intercept),
                r=float(r), p_r=float(p_r), rho=float(rho), p_rho=float(p_rho),
                r_sq=float(r_sq), adj_r_sq=float(adj_r_sq),
                p_slope=float(p_slope), se_slope=float(se_slope),
                t_slope=t_slope, df=n - 2, syx=syx,
                y_pred=y_pred.tolist(), residuals=residuals.tolist(),
                sse=sse)


# ═══════════════════════════════════════════════════════════════════
# Plotly charts
# ═══════════════════════════════════════════════════════════════════
def _layout(**kw):
    base = dict(template="plotly_white", height=420,
                margin=dict(l=40, r=20, t=30, b=40))
    base.update(kw)
    return base


def histogram_with_lines(data, mean, median):
    data = np.asarray(data, dtype=float)
    nb = min(50, max(5, int(np.ceil(np.sqrt(len(data))))))
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=data, nbinsx=nb, marker_color=COLOR_PRIMARY,
                                opacity=0.85, name="Frequency"))
    fig.add_vline(x=mean, line_dash="dash", line_color=COLOR_DANGER,
                  annotation_text=f"Mean = {mean:.3f}",
                  annotation_position="top right")
    fig.add_vline(x=median, line_dash="dot", line_color=COLOR_SUCCESS,
                  annotation_text=f"Median = {median:.3f}",
                  annotation_position="bottom right")
    fig.update_layout(**_layout(xaxis_title="Value",
                                yaxis_title="Frequency", showlegend=False))
    return fig


def box_plot(data):
    fig = go.Figure(go.Box(y=np.asarray(data, dtype=float), name="Data",
                            marker_color=COLOR_PRIMARY, boxmean=True))
    fig.update_layout(**_layout(yaxis_title="Value", showlegend=False))
    return fig


def violin_plot(data):
    fig = go.Figure(go.Violin(y=np.asarray(data, dtype=float), name="Data",
                              box_visible=True, meanline_visible=True,
                              marker_color=COLOR_PRIMARY))
    fig.update_layout(**_layout(yaxis_title="Value", showlegend=False))
    return fig


def qq_plot(data):
    data = np.asarray(data, dtype=float)
    (osm, osr), (slope, intercept, r) = stats.probplot(data, dist="norm")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers",
                              marker=dict(color=COLOR_PRIMARY, size=8),
                              name="Data"))
    fig.add_trace(go.Scatter(x=osm, y=intercept + slope * osm, mode="lines",
                              line=dict(color=COLOR_DANGER, dash="dash"),
                              name="Normal reference"))
    fig.update_layout(**_layout(xaxis_title="Theoretical Quantiles",
                                yaxis_title="Sample Quantiles"))
    return fig


def distribution_plot(dist, is_discrete, kind="pdf"):
    if is_discrete:
        lo = int(max(0, dist.ppf(0.001)))
        hi = min(int(dist.ppf(0.9999)), lo + 300)
        xs = np.arange(lo, hi + 1)
        y = dist.pmf(xs) if kind == "pdf" else dist.cdf(xs)
        fig = go.Figure()
        if kind == "pdf":
            fig.add_trace(go.Bar(x=xs, y=y, marker_color=COLOR_PRIMARY))
            ylab = "P(X = x)"
        else:
            fig.add_trace(go.Scatter(x=xs, y=y, mode="lines+markers",
                                      line=dict(color=COLOR_PRIMARY, width=2),
                                      marker=dict(size=4)))
            ylab = "F(x)"
    else:
        lo, hi = dist.ppf(0.001), dist.ppf(0.999)
        if not np.isfinite(lo):
            lo = float(dist.mean() - 5 * dist.std())
        if not np.isfinite(hi):
            hi = float(dist.mean() + 5 * dist.std())
        xs = np.linspace(lo, hi, 500)
        y = dist.pdf(xs) if kind == "pdf" else dist.cdf(xs)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xs, y=y, mode="lines",
                                  line=dict(color=COLOR_PRIMARY, width=2.5),
                                  fill="tozeroy",
                                  fillcolor="rgba(8,145,178,0.15)"))
        ylab = "f(x)" if kind == "pdf" else "F(x)"
    fig.update_layout(**_layout(xaxis_title="x", yaxis_title=ylab,
                                showlegend=False))
    return fig


def test_distribution_plot(dist_type, test_stat, alpha,
                            df=None, df2=None, two_tailed=True):
    """Plot the null distribution with rejection regions + observed stat."""
    if dist_type == "z":
        dist, xlabel = stats.norm(), "z"
    elif dist_type == "t":
        if not df or df <= 0:
            raise ValueError("t requires positive df.")
        dist, xlabel = stats.t(df=df), "t"
    elif dist_type == "chi2":
        if not df or df <= 0:
            raise ValueError("chi2 requires positive df.")
        dist, xlabel = stats.chi2(df=df), "Chi-square"
    elif dist_type == "f":
        if not df or df <= 0 or not df2 or df2 <= 0:
            raise ValueError("F requires positive df1 and df2.")
        dist, xlabel = stats.f(dfn=df, dfd=df2), "F"
    else:
        raise ValueError(f"Unknown distribution: {dist_type}")

    if two_tailed:
        crit_lo = float(dist.ppf(alpha / 2))
        crit_hi = float(dist.ppf(1 - alpha / 2))
    else:
        crit_lo = None
        crit_hi = float(dist.ppf(1 - alpha))

    lo_q = 0.0001 if dist_type in ("chi2", "f") else 0.0005
    hi_q = 0.9999 if dist_type in ("chi2", "f") else 0.9995
    lo = float(dist.ppf(lo_q))
    hi = float(dist.ppf(hi_q))
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi):
        hi = 10.0
    pts = [test_stat, crit_hi]
    if crit_lo is not None:
        pts.append(crit_lo)
    lo = min(lo, min(pts) - 0.5)
    hi = max(hi, max(pts) + 0.5)
    xs = np.linspace(lo, hi, 600)
    ys = dist.pdf(xs)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                              line=dict(color=COLOR_PRIMARY, width=2),
                              name="Null distribution"))

    if two_tailed:
        xl = xs[xs <= crit_lo]
        if len(xl):
            fig.add_trace(go.Scatter(x=xl, y=dist.pdf(xl), fill="tozeroy",
                                      fillcolor="rgba(220,38,38,0.25)",
                                      mode="lines",
                                      line=dict(color="rgba(0,0,0,0)"),
                                      name=f"Reject (alpha/2={alpha/2:.3f})"))
        xr = xs[xs >= crit_hi]
        if len(xr):
            fig.add_trace(go.Scatter(x=xr, y=dist.pdf(xr), fill="tozeroy",
                                      fillcolor="rgba(220,38,38,0.25)",
                                      mode="lines",
                                      line=dict(color="rgba(0,0,0,0)"),
                                      showlegend=False))
        fig.add_vline(x=crit_lo, line_dash="dash", line_color=COLOR_DANGER,
                      line_width=1.5,
                      annotation_text=f"crit = {crit_lo:.3f}",
                      annotation_position="top left")
        fig.add_vline(x=crit_hi, line_dash="dash", line_color=COLOR_DANGER,
                      line_width=1.5,
                      annotation_text=f"crit = {crit_hi:.3f}",
                      annotation_position="top right")
    else:
        xr = xs[xs >= crit_hi]
        if len(xr):
            fig.add_trace(go.Scatter(x=xr, y=dist.pdf(xr), fill="tozeroy",
                                      fillcolor="rgba(220,38,38,0.25)",
                                      mode="lines",
                                      line=dict(color="rgba(0,0,0,0)"),
                                      name=f"Reject (alpha={alpha:.3f})"))
        fig.add_vline(x=crit_hi, line_dash="dash", line_color=COLOR_DANGER,
                      line_width=1.5,
                      annotation_text=f"crit = {crit_hi:.3f}",
                      annotation_position="top right")

    fig.add_vline(x=test_stat, line_color=COLOR_DANGER, line_width=3,
                  annotation_text=f"obs = {test_stat:.3f}",
                  annotation_position="top")
    fig.update_layout(**_layout(
        xaxis_title=xlabel, yaxis_title="Density",
        legend=dict(orientation="h", yanchor="bottom", y=-0.3),
        height=420,
    ))
    return fig


def ci_bar_plot(estimate, lo, hi, conf, xlabel="Parameter"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[0, 0], mode="lines",
        line=dict(color=COLOR_PRIMARY, width=10),
        name=f"{int(conf * 100)}% CI",
    ))
    for v in (lo, hi):
        fig.add_trace(go.Scatter(x=[v, v], y=[-0.2, 0.2], mode="lines",
                                  line=dict(color=COLOR_PRIMARY, width=3),
                                  showlegend=False))
    fig.add_trace(go.Scatter(
        x=[estimate], y=[0], mode="markers",
        marker=dict(size=18, color=COLOR_DANGER, symbol="diamond"),
        name=f"Estimate = {estimate:.4f}",
    ))
    fig.add_annotation(x=lo, y=-0.35, text=f"LCL = {lo:.4f}",
                       showarrow=False, font=dict(size=10))
    fig.add_annotation(x=hi, y=-0.35, text=f"UCL = {hi:.4f}",
                       showarrow=False, font=dict(size=10))
    fig.update_layout(
        template="plotly_white", height=250,
        xaxis_title=xlabel,
        yaxis=dict(showticklabels=False, showgrid=False,
                   zeroline=False, range=[-0.6, 0.6]),
        legend=dict(orientation="h", yanchor="bottom", y=-0.55),
        margin=dict(l=20, r=20, t=20, b=60),
    )
    return fig


def ci_comparison_plot(results_list, xlabel="Proportion"):
    fig = go.Figure()
    colors = [COLOR_PRIMARY, COLOR_SUCCESS, "#7c3aed", "#f59e0b"]
    for i, r in enumerate(results_list):
        c = colors[i % len(colors)]
        fig.add_trace(go.Scatter(
            x=[r["lo"], r["hi"]], y=[i, i], mode="lines",
            line=dict(color=c, width=8), name=r["method"],
        ))
        fig.add_trace(go.Scatter(
            x=[r["estimate"]], y=[i], mode="markers",
            marker=dict(size=12, color=COLOR_DANGER, symbol="diamond"),
            showlegend=False,
        ))
    fig.update_layout(
        template="plotly_white", height=180 + 40 * len(results_list),
        xaxis_title=xlabel,
        yaxis=dict(tickmode="array",
                   tickvals=list(range(len(results_list))),
                   ticktext=[r["method"] for r in results_list]),
        legend=dict(orientation="h", yanchor="bottom", y=-0.4),
        margin=dict(l=20, r=20, t=20, b=80),
    )
    return fig


def scatter_regression(x, y, slope, intercept):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers",
                              marker=dict(size=9, color=COLOR_PRIMARY),
                              name="Data"))
    xr = np.linspace(x.min(), x.max(), 100)
    fig.add_trace(go.Scatter(x=xr, y=slope * xr + intercept, mode="lines",
                              line=dict(color=COLOR_DANGER, width=2),
                              name="Regression line"))
    fig.update_layout(**_layout(xaxis_title="X", yaxis_title="Y"))
    return fig


def residual_plot(y_pred, residuals):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_pred, y=residuals, mode="markers",
                              marker=dict(size=9, color=COLOR_PRIMARY),
                              name="Residuals"))
    fig.add_hline(y=0, line_dash="dash", line_color=COLOR_DANGER)
    fig.update_layout(**_layout(xaxis_title="Fitted values",
                                yaxis_title="Residuals"))
    return fig


# ═══════════════════════════════════════════════════════════════════
# Export: CSV + PDF
# ═══════════════════════════════════════════════════════════════════
def array_to_csv(data, column="Value"):
    df = pd.DataFrame({column: list(data)})
    return df.to_csv(index=False).encode("utf-8")


def dict_to_csv(d):
    df = pd.DataFrame(list(d.items()), columns=["Parameter", "Value"])
    return df.to_csv(index=False).encode("utf-8")


_CHAR_MAP = {
    "μ": "mu", "σ": "sigma", "α": "alpha", "β": "beta",
    "χ²": "chi-square", "χ": "chi", "ρ": "rho", "λ": "lambda",
    "x̄": "x-bar", "ȳ": "y-bar", "p̂": "p-hat", "ŷ": "y-hat",
    "H₀": "H0", "H₁": "H1", "≠": "!=", "≤": "<=", "≥": ">=",
    "±": "+/-", "√": "sqrt", "∞": "inf", "−": "-", "·": "*",
    "×": "x", "→": "->", "₀": "0", "₁": "1", "₂": "2", "₃": "3",
    "ₙ": "n",
}


def _sanitize(text):
    if text is None:
        return ""
    text = str(text)
    for k, v in _CHAR_MAP.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="replace").decode("latin-1")


if PDF_AVAILABLE:
    class _Report(FPDF):
        def header(self):
            if self.page_no() == 1:
                self.set_font("Helvetica", "B", 22)
                self.set_text_color(30, 58, 138)
                self.cell(0, 12, "STATLAB Report", new_x="LMARGIN",
                          new_y="NEXT", align="C")
            else:
                self.set_font("Helvetica", "I", 8)
                self.set_text_color(150, 150, 150)
                self.cell(0, 6, "STATLAB Report", new_x="LMARGIN",
                          new_y="NEXT", align="R")

        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(150, 150, 150)
            self.cell(0, 10, f"Page {self.page_no()}", align="C")


def _pdf_h1(pdf, text):
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, _sanitize(text), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(8, 145, 178)
    pdf.set_line_width(0.6)
    y = pdf.get_y()
    pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
    pdf.ln(3)
    pdf.set_line_width(0.2)


def _pdf_h2(pdf, text):
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(8, 145, 178)
    pdf.cell(0, 6, _sanitize(text), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)


def _pdf_kv(pdf, k, v):
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(65, 6, _sanitize(k) + ":", border=0)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(0, 6, _sanitize(v), new_x="LMARGIN", new_y="NEXT")


def _pdf_paragraph(pdf, text):
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(0, 6, _sanitize(text), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)


def _pdf_table(pdf, headers, rows):
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(8, 145, 178)
    pdf.set_text_color(255, 255, 255)
    usable = pdf.w - pdf.l_margin - pdf.r_margin
    col_w = usable / len(headers)
    for h in headers:
        pdf.cell(col_w, 7, _sanitize(h), border=1, align="C", fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(15, 23, 42)
    fill = False
    for row in rows:
        pdf.set_fill_color(241, 245, 249) if fill else pdf.set_fill_color(255, 255, 255)
        for cell in row:
            pdf.cell(col_w, 6, _sanitize(cell), border=1, align="C", fill=True)
        pdf.ln()
        fill = not fill
    pdf.ln(2)


def _render_section(pdf, sec):
    t = sec.get("type", "text")
    if t == "heading":
        _pdf_h1(pdf, sec["text"])
    elif t == "subheading":
        _pdf_h2(pdf, sec["text"])
    elif t == "text":
        _pdf_paragraph(pdf, sec["text"])
    elif t == "kv":
        for k, v in sec["items"]:
            _pdf_kv(pdf, k, v)
    elif t == "table":
        _pdf_table(pdf, sec["headers"], sec["rows"])
    elif t == "bullets":
        for item in sec["items"]:
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(15, 23, 42)
            pdf.multi_cell(0, 6, _sanitize(f"  -  {item}"),
                            new_x="LMARGIN", new_y="NEXT")
    elif t == "spacer":
        pdf.ln(sec.get("h", 4))
    elif t == "divider":
        pdf.set_draw_color(200, 200, 200)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(3)


def generate_pdf(title, sections):
    if not PDF_AVAILABLE:
        raise RuntimeError("fpdf2 not installed. Run: pip install fpdf2")
    pdf = _Report()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(8, 145, 178)
    pdf.cell(0, 10, _sanitize(title), new_x="LMARGIN",
             new_y="NEXT", align="C")
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 5, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
             new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(4)
    for sec in sections:
        _render_section(pdf, sec)
    return bytes(pdf.output())


# ═══════════════════════════════════════════════════════════════════
# Shared UI: data input widget
# ═══════════════════════════════════════════════════════════════════
def data_input_widget(key_prefix, label="Enter your dataset"):
    st.markdown(f"##### {label}")
    tab1, tab2, tab3 = st.tabs(["✏️ Manual", "📁 Upload CSV", "🎯 Sample data"])
    data = np.array([], dtype=float)
    with tab1:
        text = st.text_area("Values (comma / space / newline)",
                             height=120, key=f"{key_prefix}_text",
                             placeholder="12.5, 14.2, 11.8, 15.1, 13.0")
        if text.strip():
            try:
                data = parse_numbers(text)
            except ValueError as e:
                st.error(str(e))
    with tab2:
        up = st.file_uploader("Upload CSV/TXT", type=["csv", "txt"],
                               key=f"{key_prefix}_file")
        if up is not None:
            try:
                df = pd.read_csv(up)
                num = df.select_dtypes(include=np.number)
                if num.shape[1] == 0:
                    st.error("No numeric columns found.")
                else:
                    col = num.columns[0]
                    data = num[col].dropna().to_numpy(dtype=float)
                    st.caption(f"Loaded {len(data)} values from '{col}'.")
            except Exception as e:
                st.error(f"Error reading file: {e}")
    with tab3:
        sample = st.selectbox("Sample dataset",
                              ["— select —", "Exam scores (n=30)",
                               "Heights in cm (n=20)", "Reaction time ms (n=25)"],
                              key=f"{key_prefix}_sample")
        if sample == "Exam scores (n=30)":
            data = np.array([72, 85, 91, 68, 74, 88, 95, 79, 81, 84, 77, 90,
                             66, 73, 89, 92, 85, 78, 82, 87, 71, 80, 86, 93,
                             75, 83, 88, 79, 81, 90], dtype=float)
        elif sample == "Heights in cm (n=20)":
            data = np.array([172, 168, 181, 175, 169, 183, 177, 165, 174, 178,
                             170, 176, 182, 167, 173, 179, 171, 180, 168, 174],
                            dtype=float)
        elif sample == "Reaction time ms (n=25)":
            data = np.round(np.random.default_rng(42).normal(280, 35, 25), 1)
    if len(data) > 0:
        st.success(f"✅ Loaded **{len(data)}** value(s).")
    return data


# ═══════════════════════════════════════════════════════════════════
# PAGE: Home
# ═══════════════════════════════════════════════════════════════════
def render_home():
    st.markdown(hero("📊 STATLAB",
                     "Advanced Statistics & Probability Analyzer"),
                unsafe_allow_html=True)
    st.markdown("""
    ### Welcome
    **STATLAB** is a complete statistical workbench for university-level
    statistics and probability coursework. Every analysis includes formulas,
    computed values, visualizations, rejection regions, and a written
    **interpretation**.

    Use the sidebar to pick a module. Every module supports:
    - **CSV export**
    - **PDF report generation**
    - **Interactive visualizations**
    - **Real, SciPy-verified calculations**
    """)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
#### 📈 Descriptive Statistics
Mean, median, mode, variance, std dev, CV, skewness, kurtosis, outliers,
histogram, box, violin, Q-Q plot.

#### 🧪 Hypothesis Testing (10 tests)
t-tests (1-sample, 2-sample, paired, Welch), Z-tests (1-sample, 1-prop,
2-prop), χ² (GOF, independence, variance), one-way ANOVA — all with
distribution plots and rejection regions.

#### 📏 Confidence Intervals (7 types)
Mean (σ known / unknown), Proportion (Wald + Wilson), Variance,
difference of means, difference of proportions.
""")
    with c2:
        st.markdown("""
#### 🎲 Probability Distributions (12)
Binomial, Poisson, Geometric, Hypergeometric, Normal, Exponential, Uniform,
Student's t, Chi-square, F, Gamma, Beta. PMF/PDF, CDF, quantiles, moments.

#### 📉 Regression & Correlation
Pearson, Spearman, linear regression, R², adj R², residuals, prediction.
""")


# ═══════════════════════════════════════════════════════════════════
# PAGE: Descriptive Statistics
# ═══════════════════════════════════════════════════════════════════
def render_descriptive():
    st.markdown(hero("📈 Descriptive Statistics",
                     "Summarize your data: central tendency, dispersion, shape, and visuals."),
                unsafe_allow_html=True)
    data = data_input_widget("desc", "Enter your dataset")
    if len(data) == 0:
        st.info("👆 Enter at least 1 numeric value.")
        return
    try:
        s = descriptive_stats(data)
    except ValueError as e:
        st.error(str(e))
        return

    st.markdown('<div class="section-header">Central Tendency</div>',
                unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Count (n)", s["n"])
    c2.metric("Mean", format_number(s["mean"]))
    c3.metric("Median", format_number(s["median"]))
    c4.metric("Mode", format_number(s["mode"]) + (" (multi)" if s["is_multi"] else ""))
    c5.metric("Sum", format_number(s["total"]))

    st.markdown('<div class="section-header">Dispersion</div>',
                unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Std Dev (s)", format_number(s["std_s"]))
    c2.metric("Variance (s²)", format_number(s["var_s"]))
    c3.metric("Range", format_number(s["data_range"]))
    c4.metric("IQR", format_number(s["iqr"]))
    c5.metric("CV", format_number(s["cv"]) if s["cv"] is not None else "N/A")

    st.markdown('<div class="section-header">Shape & Position</div>',
                unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Min", format_number(s["min"]))
    c2.metric("Q1", format_number(s["q1"]))
    c3.metric("Q3", format_number(s["q3"]))
    c4.metric("Skewness", format_number(s["skew"]))
    c5.metric("Excess Kurtosis", format_number(s["kurt"]))

    summary = pd.DataFrame({
        "Statistic": ["n", "Sum", "Mean", "Median", "Mode", "Min", "Q1",
                      "Q2 (Median)", "Q3", "Max", "Range", "IQR",
                      "Sample Variance (s²)", "Sample Std Dev (s)",
                      "Population Variance (σ²)", "Population Std Dev (σ)",
                      "Standard Error of Mean", "Coefficient of Variation",
                      "Skewness", "Excess Kurtosis", "Lower Fence",
                      "Upper Fence", "Outlier Count"],
        "Value": [
            s["n"], format_number(s["total"]), format_number(s["mean"]),
            format_number(s["median"]), format_number(s["mode"]),
            format_number(s["min"]), format_number(s["q1"]),
            format_number(s["q2"]), format_number(s["q3"]),
            format_number(s["max"]), format_number(s["data_range"]),
            format_number(s["iqr"]), format_number(s["var_s"]),
            format_number(s["std_s"]), format_number(s["var_p"]),
            format_number(s["std_p"]),
            format_number(s["sem"]) if s["sem"] is not None else "N/A",
            format_number(s["cv"]) if s["cv"] is not None else "N/A",
            format_number(s["skew"]), format_number(s["kurt"]),
            format_number(s["lo_fence"]), format_number(s["hi_fence"]),
            len(s["outliers"]),
        ],
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

    if len(s["outliers"]) > 0:
        st.warning(f"⚠️ **{len(s['outliers'])} outlier(s)** outside Tukey fences: "
                   + ", ".join(format_number(x) for x in s["outliers"]))

    st.markdown('<div class="section-header">Visualizations</div>',
                unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["📊 Histogram", "📦 Box", "🎻 Violin", "📐 Q-Q"])
    with t1:
        st.plotly_chart(histogram_with_lines(data, s["mean"], s["median"]),
                        use_container_width=True)
    with t2:
        st.plotly_chart(box_plot(data), use_container_width=True)
    with t3:
        st.plotly_chart(violin_plot(data), use_container_width=True)
    with t4:
        if len(data) >= 3:
            st.plotly_chart(qq_plot(data), use_container_width=True)
        else:
            st.info("Need at least 3 values for a Q-Q plot.")

    st.markdown('<div class="section-header">Interpretation</div>',
                unsafe_allow_html=True)
    if s["skew"] > 0.5:
        skew_t = "right-skewed (positive)"
    elif s["skew"] < -0.5:
        skew_t = "left-skewed (negative)"
    else:
        skew_t = "approximately symmetric"
    if s["kurt"] > 1:
        kurt_t = "leptokurtic (heavy tails)"
    elif s["kurt"] < -1:
        kurt_t = "platykurtic (light tails)"
    else:
        kurt_t = "mesokurtic (normal-like tails)"
    st.markdown(result_box(f"""
        <p>The dataset contains <b>{s['n']}</b> observations ranging from
        <b>{format_number(s['min'])}</b> to <b>{format_number(s['max'])}</b>.</p>
        <ul>
          <li><b>Center:</b> mean ({format_number(s['mean'])}) and median
              ({format_number(s['median'])}).</li>
          <li><b>Spread:</b> std dev = {format_number(s['std_s'])},
              IQR = {format_number(s['iqr'])}.</li>
          <li><b>Shape:</b> skewness = {format_number(s['skew'])} →
              <b>{skew_t}</b>; excess kurtosis = {format_number(s['kurt'])} →
              <b>{kurt_t}</b>.</li>
          <li><b>Outliers:</b> {len(s['outliers'])} value(s) outside Tukey
              fences [{format_number(s['lo_fence'])},
              {format_number(s['hi_fence'])}].</li>
        </ul>
    """, "info"), unsafe_allow_html=True)

    st.markdown('<div class="section-header">Export</div>',
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.download_button("📥 Download data (CSV)",
                            data=array_to_csv(data),
                            file_name="statlab_data.csv", mime="text/csv",
                            use_container_width=True)
    with col2:
        if PDF_AVAILABLE:
            sections = [
                {"type": "heading", "text": "Descriptive Statistics Report"},
                {"type": "kv", "items": [
                    ("Sample size", str(s["n"])),
                    ("Mean", format_number(s["mean"])),
                    ("Median", format_number(s["median"])),
                    ("Mode", format_number(s["mode"])),
                    ("Std dev", format_number(s["std_s"])),
                    ("Variance", format_number(s["var_s"])),
                    ("IQR", format_number(s["iqr"])),
                    ("Min / Max",
                     f"{format_number(s['min'])} / {format_number(s['max'])}"),
                    ("Skewness", format_number(s["skew"])),
                    ("Excess kurtosis", format_number(s["kurt"])),
                    ("Outliers", str(len(s["outliers"]))),
                ]},
                {"type": "heading", "text": "Complete Summary"},
                {"type": "table",
                 "headers": ["Statistic", "Value"],
                 "rows": list(zip(summary["Statistic"], summary["Value"]))},
            ]
            try:
                st.download_button(
                    "📄 Download report (PDF)",
                    data=generate_pdf("Descriptive Statistics", sections),
                    file_name="statlab_report.pdf", mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"PDF failed: {e}")
        else:
            st.info("Install `fpdf2` to enable PDF export.")


# ═══════════════════════════════════════════════════════════════════
# PAGE: Probability Distributions
# ═══════════════════════════════════════════════════════════════════
DISCRETE_DISTS = ["Binomial", "Poisson", "Geometric", "Hypergeometric"]
CONTINUOUS_DISTS = ["Normal", "Exponential", "Uniform", "Student's t",
                     "Chi-square", "F", "Gamma", "Beta"]


def _dist_params(name):
    p = {}
    if name == "Binomial":
        c1, c2 = st.columns(2)
        p["n"] = c1.number_input("n (trials)", 1, 10000, 10, 1)
        p["p"] = c2.slider("p", 0.0, 1.0, 0.5, 0.01)
    elif name == "Poisson":
        p["mu"] = st.number_input("λ", 0.01, 1000.0, 3.0, 0.1)
    elif name == "Geometric":
        p["p"] = st.slider("p", 0.01, 1.0, 0.3, 0.01)
    elif name == "Hypergeometric":
        c1, c2, c3 = st.columns(3)
        p["M"] = c1.number_input("M", 1, 100000, 50, 1)
        p["n"] = c2.number_input("n", 0, 100000, 10, 1)
        p["N"] = c3.number_input("N", 0, 100000, 5, 1)
        if p["n"] > p["M"] or p["N"] > p["M"]:
            st.error("n and N must be ≤ M.")
            return None
    elif name == "Normal":
        c1, c2 = st.columns(2)
        p["mu"] = c1.number_input("μ", -10000.0, 10000.0, 0.0, 0.1)
        p["sigma"] = c2.number_input("σ", 0.01, 10000.0, 1.0, 0.1)
    elif name == "Exponential":
        p["lambda"] = st.number_input("λ", 0.01, 1000.0, 1.0, 0.1)
    elif name == "Uniform":
        c1, c2 = st.columns(2)
        p["a"] = c1.number_input("a", value=0.0, step=0.1)
        p["b"] = c2.number_input("b", value=1.0, step=0.1)
        if p["b"] <= p["a"]:
            st.error("b must be > a.")
            return None
    elif name == "Student's t":
        p["df"] = st.number_input("df", 1.0, 10000.0, 10.0, 1.0)
    elif name == "Chi-square":
        p["df"] = st.number_input("df", 1.0, 10000.0, 5.0, 1.0)
    elif name == "F":
        c1, c2 = st.columns(2)
        p["dfn"] = c1.number_input("df1", 1.0, 10000.0, 5.0, 1.0)
        p["dfd"] = c2.number_input("df2", 1.0, 10000.0, 10.0, 1.0)
    elif name == "Gamma":
        c1, c2 = st.columns(2)
        p["alpha"] = c1.number_input("α", 0.01, 1000.0, 2.0, 0.1)
        p["theta"] = c2.number_input("θ", 0.01, 1000.0, 1.0, 0.1)
    elif name == "Beta":
        c1, c2 = st.columns(2)
        p["alpha"] = c1.number_input("α", 0.01, 1000.0, 2.0, 0.1)
        p["beta"] = c2.number_input("β", 0.01, 1000.0, 5.0, 0.1)
    return p


def _build_dist(name, p):
    return {
        "Binomial": lambda: stats.binom(n=p["n"], p=p["p"]),
        "Poisson": lambda: stats.poisson(mu=p["mu"]),
        "Geometric": lambda: stats.geom(p=p["p"]),
        "Hypergeometric": lambda: stats.hypergeom(M=p["M"], n=p["n"], N=p["N"]),
        "Normal": lambda: stats.norm(loc=p["mu"], scale=p["sigma"]),
        "Exponential": lambda: stats.expon(scale=1.0 / p["lambda"]),
        "Uniform": lambda: stats.uniform(loc=p["a"], scale=p["b"] - p["a"]),
        "Student's t": lambda: stats.t(df=p["df"]),
        "Chi-square": lambda: stats.chi2(df=p["df"]),
        "F": lambda: stats.f(dfn=p["dfn"], dfd=p["dfd"]),
        "Gamma": lambda: stats.gamma(a=p["alpha"], scale=p["theta"]),
        "Beta": lambda: stats.beta(a=p["alpha"], b=p["beta"]),
    }[name]()


def render_distributions():
    st.markdown(hero("🎲 Probability Distributions",
                     "PMF/PDF, CDF, moments, probability & quantile calculator."),
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        dtype = st.radio("Type", ["Discrete", "Continuous"], horizontal=True)
    with c2:
        name = st.selectbox("Distribution",
                            DISCRETE_DISTS if dtype == "Discrete" else CONTINUOUS_DISTS)
    params = _dist_params(name)
    if params is None:
        return
    try:
        dist = _build_dist(name, params)
    except Exception as e:
        st.error(f"Could not build distribution: {e}")
        return

    is_disc = dtype == "Discrete"
    st.markdown('<div class="section-header">Moments</div>',
                unsafe_allow_html=True)
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Mean", format_number(dist.mean()))
    mc2.metric("Variance", format_number(dist.var()))
    mc3.metric("Std Dev", format_number(dist.std()))

    t1, t2 = st.tabs(["PMF / PDF", "CDF"])
    with t1:
        st.plotly_chart(distribution_plot(dist, is_disc, "pdf"),
                        use_container_width=True)
    with t2:
        st.plotly_chart(distribution_plot(dist, is_disc, "cdf"),
                        use_container_width=True)

    st.markdown('<div class="section-header">Probability Calculator</div>',
                unsafe_allow_html=True)
    st.markdown("**P(X ≤ x)**")
    x1 = st.number_input("x", value=float(dist.mean()), key="p_x1")
    st.markdown(f"P(X ≤ {format_number(x1)}) = "
                f"**{format_number(float(dist.cdf(x1)), 6)}**")

    st.markdown("**P(X ≥ x)**")
    x2 = st.number_input("x", value=float(dist.mean()), key="p_x2")
    p_ge = float(dist.sf(x2 - 1)) if is_disc else float(dist.sf(x2))
    st.markdown(f"P(X ≥ {format_number(x2)}) = "
                f"**{format_number(p_ge, 6)}**")

    st.markdown("**P(a ≤ X ≤ b)**")
    c1, c2 = st.columns(2)
    a = c1.number_input("a", value=float(dist.mean()), key="p_a")
    b = c2.number_input("b", value=float(dist.mean() + dist.std()), key="p_b")
    if b >= a:
        p_ab = (float(dist.cdf(b) - dist.cdf(a - 1)) if is_disc
                else float(dist.cdf(b) - dist.cdf(a)))
        st.markdown(f"P({format_number(a)} ≤ X ≤ {format_number(b)}) = "
                    f"**{format_number(p_ab, 6)}**")
    else:
        st.warning("b must be ≥ a.")

    st.markdown('<div class="section-header">Quantile Calculator</div>',
                unsafe_allow_html=True)
    q = st.slider("Probability p", 0.001, 0.999, 0.5, 0.001)
    st.markdown(f"x such that P(X ≤ x) = {q}: "
                f"**x = {format_number(float(dist.ppf(q)), 6)}**")

    st.markdown('<div class="section-header">Export</div>',
                unsafe_allow_html=True)
    if PDF_AVAILABLE:
        try:
            sections = [
                {"type": "heading", "text": f"{name} Distribution Report"},
                {"type": "kv", "items": [
                    ("Parameters", ", ".join(f"{k}={v}" for k, v in params.items())),
                    ("Mean", format_number(dist.mean())),
                    ("Variance", format_number(dist.var())),
                    ("Std dev", format_number(dist.std())),
                ]},
            ]
            st.download_button(
                "📄 Download report (PDF)",
                data=generate_pdf(f"{name} Distribution", sections),
                file_name="statlab_distribution.pdf", mime="application/pdf",
            )
        except Exception as e:
            st.error(f"PDF failed: {e}")
    else:
        st.info("Install `fpdf2` to enable PDF export.")


# ═══════════════════════════════════════════════════════════════════
# PAGE: Hypothesis Testing
# ═══════════════════════════════════════════════════════════════════
TESTS = [
    "One-sample t-test",
    "One-sample Z-test",
    "Two-sample t-test (independent)",
    "Paired t-test",
    "One-proportion z-test",
    "Two-proportion z-test",
    "Chi-square goodness-of-fit",
    "Chi-square independence",
    "Chi-square variance test (two-tailed)",
    "One-way ANOVA",
]


def _show_test_result(test_name, result, alpha, h0, h1,
                       dist_type, dist_df=None, dist_df2=None, two_tailed=True,
                       extra_kv=None):
    st.markdown('<div class="section-header">Test Results</div>',
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    df_disp = result.get("df", dist_df)
    c1.metric("Test statistic", format_number(result["test_stat"]))
    c2.metric("df", format_number(df_disp) if df_disp else "—")
    c3.metric("Critical value(s)",
              format_number(result.get("crit_hi", "—")))
    c4.metric("p-value", format_p(result["p_value"]))

    decision = "REJECT H₀" if result["p_value"] < alpha else "FAIL TO REJECT H₀"
    kind = "success" if result["p_value"] < alpha else "info"
    extra = ""
    if extra_kv:
        extra = "<p>" + " | ".join(f"<b>{k}:</b> {v}" for k, v in extra_kv) + "</p>"
    st.markdown(result_box(f"""
        <p><b>{test_name}</b></p>
        <p><b>H₀:</b> {h0}</p>
        <p><b>H₁:</b> {h1}</p>
        <p><b>α:</b> {alpha}</p>
        {extra}
        <p><b>Decision:</b> <span style="font-weight:700">{decision}</span>
           (p = {format_p(result['p_value'])} vs α = {alpha})</p>
    """, kind), unsafe_allow_html=True)

    st.markdown('<div class="section-header">Distribution & Rejection Region</div>',
                unsafe_allow_html=True)
    try:
        st.plotly_chart(
            test_distribution_plot(
                dist_type, result["test_stat"], alpha,
                df=dist_df or result.get("df"), df2=dist_df2,
                two_tailed=two_tailed),
            use_container_width=True,
        )
    except Exception as e:
        st.warning(f"Could not render distribution plot: {e}")


def _test_one_sample_t(alpha):
    st.markdown("#### One-sample t-test")
    mode = st.radio("Input", ["Data", "Summary stats"], horizontal=True, key="ost_m")
    try:
        if mode == "Data":
            data = data_input_widget("ost", "Sample data")
            if len(data) < 2:
                st.info("Enter at least 2 values.")
                return
            mu0 = st.number_input("Hypothesized mean μ₀", value=0.0, key="ost_mu")
            r = one_sample_t_from_data(data, mu0)
        else:
            c1, c2, c3, c4 = st.columns(4)
            n = c1.number_input("n", 2, 1000000, 30, 1, key="ost_n")
            xbar = c2.number_input("x̄", value=0.0, key="ost_xb")
            s = c3.number_input("s", 0.0001, 10000.0, 1.0, 0.1, key="ost_s")
            mu0 = c4.number_input("μ₀", value=0.0, key="ost_mu2")
            r = one_sample_t_from_stats(n, xbar, s, mu0)
    except ValueError as e:
        st.error(str(e)); return
    _show_test_result("One-sample t-test", r, alpha,
                      f"μ = {mu0}", f"μ ≠ {mu0}", "t", dist_df=r["df"])


def _test_one_sample_z(alpha):
    st.markdown("#### One-sample Z-test")
    st.caption("σ must be KNOWN (population, not computed from the sample).")
    mode = st.radio("Input", ["Summary stats", "Data + σ"],
                    horizontal=True, key="osz_m")
    try:
        if mode == "Summary stats":
            c1, c2, c3, c4 = st.columns(4)
            n = c1.number_input("n", 1, 1000000, 30, 1, key="osz_n")
            xbar = c2.number_input("x̄", value=0.0, key="osz_xb")
            sigma = c3.number_input("σ (known)", 0.0001, 10000.0, 10.0, 0.1, key="osz_sig")
            mu0 = c4.number_input("μ₀", value=0.0, key="osz_mu")
            r = one_sample_z_from_stats(n, xbar, sigma, mu0)
        else:
            data = data_input_widget("osz", "Sample data")
            if len(data) == 0:
                return
            sigma = st.number_input("σ (population, KNOWN)", 0.0001, 10000.0,
                                    10.0, 0.1, key="osz_sig2")
            mu0 = st.number_input("μ₀", value=0.0, key="osz_mu2")
            arr = _clean(data)
            r = one_sample_z_from_stats(len(arr), float(np.mean(arr)), sigma, mu0)
    except ValueError as e:
        st.error(str(e)); return
    _show_test_result("One-sample Z-test", r, alpha,
                      f"μ = {mu0}", f"μ ≠ {mu0}", "z")


def _test_two_sample_t(alpha):
    st.markdown("#### Two-sample t-test (independent)")
    tab1, tab2 = st.tabs(["Data", "Summary stats"])
    try:
        with tab1:
            c1, c2 = st.columns(2)
            with c1:
                a = data_input_widget("tst_a", "Group A")
            with c2:
                b = data_input_widget("tst_b", "Group B")
            equal_var = st.checkbox("Assume equal variances (Student's t)",
                                    value=False)
            if len(a) < 2 or len(b) < 2:
                st.info("Enter at least 2 values per group.")
                return
            r = two_sample_t_from_data(a, b, equal_var=equal_var)
        with tab2:
            c1, c2, c3 = st.columns(3)
            n1 = c1.number_input("n1", 2, 100000, 30, 1, key="tst_n1")
            m1 = c2.number_input("x̄1", value=0.0, key="tst_m1")
            s1 = c3.number_input("s1", 0.0001, 10000.0, 1.0, 0.1, key="tst_s1")
            c4, c5, c6 = st.columns(3)
            n2 = c4.number_input("n2", 2, 100000, 30, 1, key="tst_n2")
            m2 = c5.number_input("x̄2", value=0.0, key="tst_m2")
            s2 = c6.number_input("s2", 0.0001, 10000.0, 1.0, 0.1, key="tst_s2")
            equal_var = st.checkbox("Equal variances", value=False, key="tst_ev")
            r = two_sample_t_from_stats(n1, m1, s1, n2, m2, s2, equal_var)
    except ValueError as e:
        st.error(str(e)); return
    label = "Student's pooled t-test" if r["equal_var"] else "Welch's t-test"
    _show_test_result(f"Two-sample t-test ({label})", r, alpha,
                      "μ₁ = μ₂", "μ₁ ≠ μ₂", "t", dist_df=r["df"],
                      extra_kv=[("df", f"{r['df']:.3f}"),
                                ("Mean diff", format_number(r["m1"] - r["m2"]))])


def _test_paired_t(alpha):
    st.markdown("#### Paired t-test")
    c1, c2 = st.columns(2)
    with c1:
        a = data_input_widget("pt_a", "Before")
    with c2:
        b = data_input_widget("pt_b", "After")
    try:
        r = paired_t_from_data(a, b)
    except ValueError as e:
        st.error(str(e)); return
    _show_test_result("Paired t-test", r, alpha,
                      "μ_diff = 0", "μ_diff ≠ 0", "t", dist_df=r["df"],
                      extra_kv=[("Mean diff", format_number(r["mean_diff"]))])


def _test_one_prop_z(alpha):
    st.markdown("#### One-proportion z-test")
    c1, c2, c3 = st.columns(3)
    x = c1.number_input("Successes x", 0, 1000000, 55, 1, key="op_x")
    n = c2.number_input("n", 1, 1000000, 100, 1, key="op_n")
    p0 = c3.slider("p₀", 0.001, 0.999, 0.5, 0.001)
    try:
        r = one_prop_z(x, n, p0)
    except ValueError as e:
        st.error(str(e)); return
    _show_test_result("One-proportion z-test", r, alpha,
                      f"p = {p0}", f"p ≠ {p0}", "z",
                      extra_kv=[("p̂", format_number(r["p_hat"]))])


def _test_two_prop_z(alpha):
    st.markdown("#### Two-proportion z-test")
    c1, c2, c3, c4 = st.columns(4)
    x1 = c1.number_input("x1", 0, 1000000, 40, 1)
    n1 = c2.number_input("n1", 1, 1000000, 100, 1, key="tp_n1")
    x2 = c3.number_input("x2", 0, 1000000, 55, 1)
    n2 = c4.number_input("n2", 1, 1000000, 100, 1, key="tp_n2")
    try:
        r = two_prop_z(x1, n1, x2, n2)
    except ValueError as e:
        st.error(str(e)); return
    _show_test_result("Two-proportion z-test", r, alpha,
                      "p1 = p2", "p1 ≠ p2", "z",
                      extra_kv=[("p̂1", format_number(r["p1"])),
                                ("p̂2", format_number(r["p2"])),
                                ("p̂ pooled", format_number(r["p_pool"]))])


def _test_chi2_gof(alpha):
    st.markdown("#### Chi-square goodness-of-fit")
    obs_text = st.text_area("Observed frequencies",
                            value="25, 30, 20, 25", height=80)
    exp_mode = st.radio("Expected", ["Equal", "Custom"], horizontal=True)
    try:
        observed = parse_numbers(obs_text)
        if exp_mode == "Equal":
            r = chi2_gof(observed)
        else:
            exp_text = st.text_area("Expected frequencies",
                                     value=", ".join(["25"] * len(observed)),
                                     height=80)
            r = chi2_gof(observed, parse_numbers(exp_text))
    except ValueError as e:
        st.error(str(e)); return
    _show_test_result("Chi-square goodness-of-fit", r, alpha,
                      "Observed follows expected distribution",
                      "Observed differs from expected",
                      "chi2", dist_df=r["df"], two_tailed=False)


def _test_chi2_ind(alpha):
    st.markdown("#### Chi-square test of independence")
    table_text = st.text_area("Contingency table (one row per line)",
                               value="30, 20, 10\n15, 25, 20", height=120)
    try:
        table = parse_table(table_text)
        r = chi2_independence(table)
    except ValueError as e:
        st.error(str(e)); return
    _show_test_result("Chi-square independence", r, alpha,
                      "Variables are independent",
                      "Variables are not independent",
                      "chi2", dist_df=r["df"], two_tailed=False)
    with st.expander("Expected frequencies"):
        st.dataframe(r["expected"], use_container_width=True)


def _test_chi2_variance(alpha):
    st.markdown("#### Chi-square test for variance (two-tailed)")
    st.caption("H₀: σ² = σ₀²    H₁: σ² ≠ σ₀²")
    mode = st.radio("Input", ["Data", "Summary stats"],
                    horizontal=True, key="cv_m")
    try:
        if mode == "Data":
            data = data_input_widget("cv", "Sample data")
            if len(data) < 2:
                st.info("Need at least 2 values.")
                return
            sigma0 = st.number_input("σ₀ (hypothesized population std)",
                                      0.0001, 10000.0, 1.0, 0.1, key="cv_s0")
            arr = _clean(data)
            r = chi2_variance_from_stats(len(arr),
                                          float(np.std(arr, ddof=1)),
                                          sigma0, alpha)
        else:
            c1, c2, c3 = st.columns(3)
            n = c1.number_input("n", 2, 1000000, 30, 1, key="cv_n")
            s = c2.number_input("s (sample std)", 0.0001, 10000.0,
                                 1.0, 0.1, key="cv_s")
            sigma0 = c3.number_input("σ₀", 0.0001, 10000.0, 1.0, 0.1,
                                       key="cv_s0b")
            r = chi2_variance_from_stats(n, s, sigma0, alpha)
    except ValueError as e:
        st.error(str(e)); return

    st.markdown('<div class="section-header">Test Results</div>',
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test statistic", format_number(r["test_stat"]))
    c2.metric("df", r["df"])
    c3.metric("Critical values",
              f"{format_number(r['crit_lo'])} / {format_number(r['crit_hi'])}")
    c4.metric("p-value", format_p(r["p_value"]))
    reject = r["p_value"] < alpha
    st.markdown(result_box(f"""
        <p><b>H₀:</b> σ² = {format_number(r['sigma0'] ** 2)}</p>
        <p><b>H₁:</b> σ² ≠ {format_number(r['sigma0'] ** 2)}</p>
        <p><b>Decision:</b> <span style="font-weight:700">
        {'REJECT H₀' if reject else 'FAIL TO REJECT H₀'}</span>
        (p = {format_p(r['p_value'])} vs α = {alpha})</p>
    """, "success" if reject else "info"), unsafe_allow_html=True)
    st.plotly_chart(
        test_distribution_plot("chi2", r["test_stat"], alpha,
                                df=r["df"], two_tailed=True),
        use_container_width=True,
    )


def _test_anova(alpha):
    st.markdown("#### One-way ANOVA")
    text = st.text_area("Groups (one line each)",
                        value="70, 72, 68, 75\n80, 85, 78, 82\n65, 68, 62, 70",
                        height=150)
    try:
        groups = [parse_numbers(line)
                  for line in text.strip().splitlines() if line.strip()]
        r = one_way_anova(groups)
    except ValueError as e:
        st.error(str(e)); return
    _show_test_result("One-way ANOVA", r, alpha,
                      "All group means are equal",
                      "At least one mean differs",
                      "f", dist_df=r["df1"], dist_df2=r["df2"],
                      two_tailed=False)


def render_inference():
    st.markdown(hero("🧪 Hypothesis Testing",
                     "Full test suite with distribution plots and rejection regions."),
                unsafe_allow_html=True)
    test = st.selectbox("Select test", TESTS)
    alpha = st.slider("α", 0.01, 0.20, 0.05, 0.01)
    dispatch = {
        TESTS[0]: _test_one_sample_t,
        TESTS[1]: _test_one_sample_z,
        TESTS[2]: _test_two_sample_t,
        TESTS[3]: _test_paired_t,
        TESTS[4]: _test_one_prop_z,
        TESTS[5]: _test_two_prop_z,
        TESTS[6]: _test_chi2_gof,
        TESTS[7]: _test_chi2_ind,
        TESTS[8]: _test_chi2_variance,
        TESTS[9]: _test_anova,
    }
    dispatch[test](alpha)


# ═══════════════════════════════════════════════════════════════════
# PAGE: Confidence Intervals
# ═══════════════════════════════════════════════════════════════════
CI_TYPES = [
    "Mean (σ known) — Z",
    "Mean (σ unknown) — t",
    "Proportion — Wald",
    "Proportion — Wilson (recommended)",
    "Variance — Chi-square",
    "Difference of means (pooled t)",
    "Difference of proportions",
]


def _render_ci_result(r, xlabel):
    st.markdown('<div class="section-header">Result</div>',
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Estimate", format_number(r["estimate"]))
    c2.metric("Margin of error", format_number(r["half"]))
    c3.metric("Lower bound", format_number(r["lo"]))
    c4.metric("Upper bound", format_number(r["hi"]))
    st.plotly_chart(ci_bar_plot(r["estimate"], r["lo"], r["hi"],
                                 r["conf"], xlabel=xlabel),
                    use_container_width=True)

    contains_zero = r["lo"] <= 0 <= r["hi"]
    interp = (f"We are {int(r['conf'] * 100)}% confident the true "
              f"{xlabel.lower()} lies between {format_number(r['lo'])} "
              f"and {format_number(r['hi'])}.")
    if xlabel.lower().startswith("difference") and contains_zero:
        interp += (" The interval contains 0, so the difference is not "
                   "significant at this confidence level.")
    st.markdown(result_box(f"<p><b>Method:</b> {r['method']}</p>"
                            f"<p>{interp}</p>", "info"),
                unsafe_allow_html=True)


def render_confidence_intervals():
    st.markdown(hero("📏 Confidence Intervals",
                     "7 CI types including Wilson score for proportions."),
                unsafe_allow_html=True)
    ctype = st.selectbox("Interval type", CI_TYPES)
    conf = st.slider("Confidence level", 0.80, 0.999, 0.95, 0.001)

    try:
        if ctype == CI_TYPES[0]:
            c1, c2, c3, c4 = st.columns(4)
            xbar = c1.number_input("x̄", value=50.0)
            sigma = c2.number_input("σ", 0.0001, 10000.0, 10.0, 0.1)
            n = c3.number_input("n", 1, 1000000, 30, 1)
            _render_ci_result(ci_mean_z(xbar, sigma, n, conf), "Mean")

        elif ctype == CI_TYPES[1]:
            c1, c2, c3, c4 = st.columns(4)
            xbar = c1.number_input("x̄", value=50.0)
            s = c2.number_input("s", 0.0001, 10000.0, 10.0, 0.1)
            n = c3.number_input("n", 2, 1000000, 30, 1)
            _render_ci_result(ci_mean_t(xbar, s, n, conf), "Mean")

        elif ctype in (CI_TYPES[2], CI_TYPES[3]):
            c1, c2 = st.columns(2)
            x = c1.number_input("Successes x", 0, 1000000, 55, 1)
            n = c2.number_input("n", 1, 1000000, 100, 1)
            wald = ci_proportion_wald(x, n, conf)
            wilson = ci_proportion_wilson(x, n, conf)
            primary = wald if ctype == CI_TYPES[2] else wilson
            _render_ci_result(primary, "Proportion")
            st.markdown('<div class="section-header">Wald vs Wilson Comparison</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(ci_comparison_plot([wald, wilson],
                                               xlabel="Proportion"),
                            use_container_width=True)
            st.caption("Wilson is more reliable for small n or proportions "
                       "near 0 or 1. Wald can produce intervals outside [0, 1].")

        elif ctype == CI_TYPES[4]:
            c1, c2, c3 = st.columns(3)
            s = c1.number_input("s (sample std)", 0.0001, 10000.0, 10.0, 0.1)
            n = c2.number_input("n", 2, 1000000, 30, 1)
            _render_ci_result(ci_variance(s, n, conf), "Variance")

        elif ctype == CI_TYPES[5]:
            c1, c2, c3 = st.columns(3)
            n1 = c1.number_input("n1", 2, 100000, 30, 1)
            m1 = c2.number_input("x̄1", value=50.0)
            s1 = c3.number_input("s1", 0.0001, 10000.0, 10.0, 0.1)
            c4, c5, c6 = st.columns(3)
            n2 = c4.number_input("n2", 2, 100000, 30, 1)
            m2 = c5.number_input("x̄2", value=45.0)
            s2 = c6.number_input("s2", 0.0001, 10000.0, 10.0, 0.1)
            _render_ci_result(ci_diff_means_pooled(n1, m1, s1, n2, m2, s2, conf),
                              "Difference of means")

        elif ctype == CI_TYPES[6]:
            c1, c2 = st.columns(2)
            x1 = c1.number_input("x1", 0, 1000000, 40, 1)
            n1 = c2.number_input("n1", 1, 1000000, 100, 1, key="cip_n1")
            c3, c4 = st.columns(2)
            x2 = c3.number_input("x2", 0, 1000000, 55, 1)
            n2 = c4.number_input("n2", 1, 1000000, 100, 1, key="cip_n2")
            _render_ci_result(ci_diff_proportions(x1, n1, x2, n2, conf),
                              "Difference of proportions")
    except ValueError as e:
        st.error(str(e))


# ═══════════════════════════════════════════════════════════════════
# PAGE: Regression & Correlation
# ═══════════════════════════════════════════════════════════════════
def render_regression():
    st.markdown(hero("📉 Regression & Correlation",
                     "Pearson, Spearman, linear model, residuals, prediction."),
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        x_text = st.text_area("X", height=120,
                              value="1, 2, 3, 4, 5, 6, 7, 8, 9, 10")
    with c2:
        y_text = st.text_area("Y", height=120,
                              value="2.3, 4.1, 6.2, 7.9, 10.4, 12.1, "
                                    "14.5, 16.2, 18.0, 20.3")
    try:
        x = parse_numbers(x_text)
        y = parse_numbers(y_text)
        r = linear_regression(x, y)
    except ValueError as e:
        st.error(str(e)); return

    st.markdown('<div class="section-header">Model Summary</div>',
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Slope (b₁)", format_number(r["slope"]))
    c2.metric("Intercept (b₀)", format_number(r["intercept"]))
    c3.metric("R", format_number(r["r"]))
    c4.metric("R²", format_number(r["r_sq"]))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Adjusted R²", format_number(r["adj_r_sq"]))
    c2.metric("Std error", format_number(r["syx"]))
    c3.metric("t (slope)", format_number(r["t_slope"]))
    c4.metric("p (slope)", format_p(r["p_slope"]))

    sign = "+" if r["intercept"] >= 0 else "-"
    st.markdown(result_box(
        f"<b>Fitted model:</b> ŷ = {format_number(r['slope'])}·x {sign} "
        f"{format_number(abs(r['intercept']))}", "info"),
        unsafe_allow_html=True)

    st.markdown('<div class="section-header">Correlation</div>',
                unsafe_allow_html=True)
    cc1, cc2 = st.columns(2)
    cc1.metric("Pearson r", format_number(r["r"]))
    cc1.caption(f"p = {format_p(r['p_r'])}")
    cc2.metric("Spearman ρ", format_number(r["rho"]))
    cc2.caption(f"p = {format_p(r['p_rho'])}")

    t1, t2 = st.tabs(["Scatter + line", "Residuals"])
    with t1:
        st.plotly_chart(scatter_regression(x, y, r["slope"], r["intercept"]),
                        use_container_width=True)
    with t2:
        st.plotly_chart(residual_plot(r["y_pred"], r["residuals"]),
                        use_container_width=True)

    st.markdown('<div class="section-header">Prediction</div>',
                unsafe_allow_html=True)
    x_new = st.number_input("Predict y for x =", value=float(np.mean(x)))
    y_new = r["slope"] * x_new + r["intercept"]
    st.markdown(result_box(f"Predicted: <b>ŷ = {format_number(y_new)}</b>",
                           "success"), unsafe_allow_html=True)

    strength = ("weak" if abs(r["r"]) <= 0.5
                else "moderate" if abs(r["r"]) <= 0.8 else "strong")
    direction = "positive" if r["r"] > 0 else "negative"
    sig = "significant" if r["p_slope"] < 0.05 else "not significant"
    st.markdown(result_box(f"""
        <p>There is a <b>{strength} {direction}</b> linear relationship
        (r = {format_number(r['r'])}, R² = {format_number(r['r_sq'])}).</p>
        <p>About <b>{format_number(r['r_sq'] * 100, 2)}%</b> of variance in Y
        is explained by X.</p>
        <p>The slope is {sig} (t = {format_number(r['t_slope'])},
        p = {format_p(r['p_slope'])}).</p>
    """, "info"), unsafe_allow_html=True)

    st.markdown('<div class="section-header">Export</div>',
                unsafe_allow_html=True)
    if PDF_AVAILABLE:
        try:
            sections = [
                {"type": "heading", "text": "Linear Regression Report"},
                {"type": "kv", "items": [
                    ("Sample size", str(r["n"])),
                    ("Slope", format_number(r["slope"])),
                    ("Intercept", format_number(r["intercept"])),
                    ("R", format_number(r["r"])),
                    ("R^2", format_number(r["r_sq"])),
                    ("Adjusted R^2", format_number(r["adj_r_sq"])),
                    ("Std error", format_number(r["syx"])),
                    ("Slope t-stat", format_number(r["t_slope"])),
                    ("Slope p-value", format_p(r["p_slope"])),
                    ("Pearson r", format_number(r["r"])),
                    ("Spearman rho", format_number(r["rho"])),
                ]},
            ]
            st.download_button(
                "📄 Download report (PDF)",
                data=generate_pdf("Linear Regression", sections),
                file_name="statlab_regression.pdf", mime="application/pdf",
            )
        except Exception as e:
            st.error(f"PDF failed: {e}")
    else:
        st.info("Install `fpdf2` to enable PDF export.")


# ═══════════════════════════════════════════════════════════════════
# MAIN / ROUTING
# ═══════════════════════════════════════════════════════════════════
def main():
    st.sidebar.markdown("## 📊 STATLAB")
    st.sidebar.caption("Advanced Statistics & Probability Analyzer")
    st.sidebar.markdown("---")

    PAGES = {
        "🏠  Home":                      render_home,
        "📈  Descriptive Statistics":    render_descriptive,
        "🎲  Probability Distributions": render_distributions,
        "🧪  Hypothesis Testing":        render_inference,
        "📏  Confidence Intervals":      render_confidence_intervals,
        "📉  Regression & Correlation":  render_regression,
    }
    sel = st.sidebar.radio("Navigation", list(PAGES.keys()),
                            label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.caption("Streamlit · SciPy · Plotly")

    PAGES[sel]()


if __name__ == "__main__":
    main()