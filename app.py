"""Zippto Night Owl - executive dashboard (Streamlit).

Run locally:  streamlit run app.py
Data: data/orders_clean.parquet, data/experiment_assignment.parquet, data/stores.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats

# ----------------------------------------------------------------------------- config
DATA_DIR = Path(__file__).resolve().parent
LAUNCH = pd.Timestamp("2026-09-28")
LAUNCH_WEEK = "2026-09-28"
GROUPS = ["control", "free_delivery"]
GROUP_LABEL = {"control": "Control", "free_delivery": "Free delivery"}
HOUR_BANDS = ["00-03 Night", "04-11 Morning", "12-17 Afternoon", "18-23 Evening"]
CITIES = ["Bengaluru", "Gurugram", "Hyderabad", "Mumbai"]

NAVY = "#1F2A44"
TEAL = "#0E8A8A"
BLUE = "#3B6FB6"
RED = "#D64545"
GREEN = "#2E9E5B"
AMBER = "#E0A100"
GREY = "#8A94A6"
LIGHT = "#E8ECF3"


# ----------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading cleaned orders...")
def load_data():
    orders = pd.read_parquet(DATA_DIR / "orders_clean.parquet")
    for c in ["store_id", "city", "status", "order_date", "order_week",
              "day_part", "hour_band", "experiment_group"]:
        orders[c] = orders[c].astype(str)
    assign = pd.read_parquet(DATA_DIR / "experiment_assignment.parquet")
    assign["experiment_group"] = assign["experiment_group"].astype(str)
    stores = pd.read_parquet(DATA_DIR / "stores.parquet")
    return orders, assign, stores


# ----------------------------------------------------------------------------- formatting
def inr(x: float, decimals: int = 2) -> str:
    """Indian digit grouping, e.g. 95107808.25 -> ₹9,51,07,808.25 ; negatives -> -₹21.52"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    sign = "-" if x < 0 else ""
    s = f"{abs(x):.{decimals}f}"
    whole, _, frac = s.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return f"{sign}₹{whole}" + (f".{frac}" if decimals else "")


def crore(x: float) -> str:
    return "–" if x is None or np.isnan(x) else f"{'-' if x < 0 else ''}₹{abs(x) / 1e7:.2f} Cr"


def pct(x: float, d: int = 2) -> str:
    return "–" if x is None or np.isnan(x) else f"{x * 100:.{d}f}%"


def num(x: float, d: int = 0) -> str:
    return "–" if x is None or np.isnan(x) else f"{x:,.{d}f}"


def safe_div(a, b):
    return float(a) / float(b) if b else np.nan


# ----------------------------------------------------------------------------- metrics
def apply_filters(orders: pd.DataFrame, cities, bands, weeks, groups) -> pd.DataFrame:
    m = (
        orders["city"].isin(cities)
        & orders["hour_band"].isin(bands)
        & orders["order_week"].isin(weeks)
        & orders["experiment_group"].isin(groups)
    )
    return orders[m]


def delivered(df):
    return df[df["is_delivered"] == 1]


def since_launch(df):
    return df[df["since_launch"] == 1]


def night_repeat_rate(d_sl: pd.DataFrame) -> float:
    n = d_sl[d_sl["day_part"] == "Night"]
    if n.empty:
        return np.nan
    per_cust = n.groupby("customer_id").size()
    return float((per_cust >= 2).mean())


def refund_rate(df: pd.DataFrame, day_part: str | None = None) -> float:
    """Refunded GMV / delivered GMV, using the original order time for 'since launch'."""
    base = df[df["since_launch_original_time"] == 1]
    if day_part:
        base = base[base["day_part"] == day_part]
    refunded = -base.loc[base["is_refunded"] == 1, "gmv"].sum()
    deliv = base.loc[base["is_delivered"] == 1, "gmv"].sum()
    return safe_div(refunded, deliv)


def compute_kpis(f: pd.DataFrame) -> dict:
    d_all = delivered(f)
    d_sl = since_launch(d_all)
    net_rows = f[(f["since_launch"] == 1) & f["status"].isin(["DELIVERED", "REFUNDED"])]
    day = d_sl[d_sl["day_part"] == "Day"]
    night = d_sl[d_sl["day_part"] == "Night"]
    return {
        "delivered_all": int(len(d_all)),
        "delivered_since_launch": int(len(d_sl)),
        "net_gmv": float(net_rows["gmv"].sum()),
        "aov": float(d_sl["gmv"].mean()) if len(d_sl) else np.nan,
        "margin_per_order": float(d_sl["contribution_margin"].mean()) if len(d_sl) else np.nan,
        "margin_day": float(day["contribution_margin"].mean()) if len(day) else np.nan,
        "margin_night": float(night["contribution_margin"].mean()) if len(night) else np.nan,
        "night_repeat_rate": night_repeat_rate(d_sl),
        "on_time": float(d_sl["is_on_time"].mean()) if len(d_sl) else np.nan,
        "night_share": safe_div(len(night), len(d_sl)),
        "aov_day": float(day["gmv"].mean()) if len(day) else np.nan,
        "aov_night": float(night["gmv"].mean()) if len(night) else np.nan,
        "on_time_day": float(day["is_on_time"].mean()) if len(day) else np.nan,
        "on_time_night": float(night["is_on_time"].mean()) if len(night) else np.nan,
        "refund_rate": refund_rate(f),
        "refund_rate_day": refund_rate(f, "Day"),
        "refund_rate_night": refund_rate(f, "Night"),
    }


def net_gmv_by_city(f: pd.DataFrame) -> pd.Series:
    net_rows = f[(f["since_launch"] == 1) & f["status"].isin(["DELIVERED", "REFUNDED"])]
    return net_rows.groupby("city")["gmv"].sum().sort_values(ascending=False)


def day_night_table(f: pd.DataFrame) -> pd.DataFrame:
    k = compute_kpis(f)
    d_sl = since_launch(delivered(f))
    rows = []
    for label, part in [("Day", "Day"), ("Night", "Night"), ("All", None)]:
        sub = d_sl if part is None else d_sl[d_sl["day_part"] == part]
        rows.append({
            "Segment": label,
            "Delivered orders": len(sub),
            "Share of orders": safe_div(len(sub), len(d_sl)),
            "AOV": sub["gmv"].mean() if len(sub) else np.nan,
            "On-time %": sub["is_on_time"].mean() if len(sub) else np.nan,
            "Margin per order": sub["contribution_margin"].mean() if len(sub) else np.nan,
            "Refund rate": refund_rate(f, part),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- experiment (M4)
def experiment_user_level(f: pd.DataFrame, assign: pd.DataFrame, groups) -> pd.DataFrame:
    """One row per assigned user in the selected groups, with night-order counts (0 if none)."""
    users = assign[assign["experiment_group"].isin(groups)][["customer_id", "experiment_group"]].copy()
    d_sl = since_launch(delivered(f))
    night = d_sl[d_sl["day_part"] == "Night"].groupby("customer_id").size()
    anyd = d_sl.groupby("customer_id").size()
    users["night_orders"] = users["customer_id"].map(night).fillna(0).astype(int)
    users["delivered_orders"] = users["customer_id"].map(anyd).fillna(0).astype(int)
    return users


def welch(a: np.ndarray, b: np.ndarray) -> dict:
    """Welch two-sample t-test of mean(a) - mean(b) with 95% CI."""
    if len(a) < 2 or len(b) < 2:
        return {k: np.nan for k in ["diff", "t", "df", "p", "ci_low", "ci_high", "se"]}
    res = stats.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(va / len(a) + vb / len(b))
    df = (va / len(a) + vb / len(b)) ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
    diff = a.mean() - b.mean()
    tc = stats.t.ppf(0.975, df)
    return {"diff": float(diff), "t": float(res.statistic), "df": float(df), "p": float(res.pvalue),
            "ci_low": float(diff - tc * se), "ci_high": float(diff + tc * se), "se": float(se)}


def two_prop(x1, n1, x2, n2) -> dict:
    """Difference in proportions with 95% CI and two-sided z-test p-value."""
    if not n1 or not n2:
        return {"diff": np.nan, "p": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    p1, p2 = x1 / n1, x2 / n2
    diff = p1 - p2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    pp = (x1 + x2) / (n1 + n2)
    se0 = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    z = diff / se0 if se0 else np.nan
    return {"diff": diff, "p": float(2 * stats.norm.sf(abs(z))) if se0 else np.nan,
            "ci_low": diff - 1.96 * se, "ci_high": diff + 1.96 * se}


def experiment_summary(f: pd.DataFrame, assign: pd.DataFrame, groups) -> dict:
    users = experiment_user_level(f, assign, groups)
    d_sl = since_launch(delivered(f))
    out = {}
    for g in GROUPS:
        u = users[users["experiment_group"] == g]
        dg = d_sl[d_sl["experiment_group"] == g]
        ng = dg[dg["day_part"] == "Night"]
        n_users = len(u)
        out[g] = {
            "users": n_users,
            "night_orders": int(u["night_orders"].sum()),
            "night_orders_per_user": safe_div(u["night_orders"].sum(), n_users),
            "night_conversion": safe_div((u["night_orders"] > 0).sum(), n_users),
            "night_repeat_users": safe_div((u["night_orders"] >= 2).sum(), n_users),
            "any_order_conversion": safe_div((u["delivered_orders"] > 0).sum(), n_users),
            "delivered_orders": int(len(dg)),
            "aov": float(dg["gmv"].mean()) if len(dg) else np.nan,
            "margin_per_order": float(dg["contribution_margin"].mean()) if len(dg) else np.nan,
            "night_aov": float(ng["gmv"].mean()) if len(ng) else np.nan,
            "night_margin_per_order": float(ng["contribution_margin"].mean()) if len(ng) else np.nan,
            "night_margin_total": float(ng["contribution_margin"].sum()),
            "margin_total": float(dg["contribution_margin"].sum()),
            "margin_per_user": safe_div(dg["contribution_margin"].sum(), n_users),
        }
    a = users.loc[users["experiment_group"] == "free_delivery", "night_orders"].to_numpy(float)
    b = users.loc[users["experiment_group"] == "control", "night_orders"].to_numpy(float)
    test = welch(a, b)
    c, t = out["control"], out["free_delivery"]
    lift = safe_div(t["night_orders_per_user"] - c["night_orders_per_user"], c["night_orders_per_user"])
    conv = two_prop((users["experiment_group"].eq("free_delivery") & users["night_orders"].gt(0)).sum(), t["users"],
                    (users["experiment_group"].eq("control") & users["night_orders"].gt(0)).sum(), c["users"])
    # order-level Welch tests (AOV, margin per order) on delivered since-launch orders
    def order_test(col, night_only):
        dd = d_sl[d_sl["day_part"] == "Night"] if night_only else d_sl
        return welch(dd.loc[dd["experiment_group"] == "free_delivery", col].to_numpy(float),
                     dd.loc[dd["experiment_group"] == "control", col].to_numpy(float))
    return {"groups": out, "test": test, "lift": lift, "conversion_test": conv,
            "aov_test": order_test("gmv", False), "margin_test": order_test("contribution_margin", False),
            "night_margin_test": order_test("contribution_margin", True), "users": users}


def weekly_experiment(f: pd.DataFrame, assign: pd.DataFrame, groups) -> pd.DataFrame:
    users = assign[assign["experiment_group"].isin(groups)].groupby("experiment_group").size()
    night = since_launch(delivered(f))
    night = night[night["day_part"] == "Night"]
    w = night.groupby(["order_week", "experiment_group"]).size().unstack(fill_value=0)
    w = w[w.index >= LAUNCH_WEEK]
    for g in GROUPS:
        if g not in w.columns:
            w[g] = 0
    out = pd.DataFrame(index=w.index)
    for g in GROUPS:
        out[g] = w[g] / users.get(g, np.nan)
    out["lift"] = out["free_delivery"] / out["control"] - 1
    return out.reset_index()


# ----------------------------------------------------------------------------- charts
def style_fig(fig, height=380, title=None):
    fig.update_layout(
        template="plotly_white", height=height, title=title,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=NAVY),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def bar_margin_by_city(d_sl):
    g = d_sl.groupby("city").agg(margin=("contribution_margin", "mean"), orders=("order_id", "size")).reset_index()
    g = g.sort_values("margin", ascending=False)
    colors = [GREEN if v >= 0 else RED for v in g["margin"]]
    fig = go.Figure(go.Bar(x=g["city"], y=g["margin"], marker_color=colors,
                          text=[inr(v) for v in g["margin"]], textposition="outside",
                          customdata=g["orders"],
                          hovertemplate="%{x}<br>Margin/order: ₹%{y:.2f}<br>Delivered orders: %{customdata:,}<extra></extra>"))
    fig.add_hline(y=0, line_color=NAVY, line_width=1)
    fig.update_yaxes(title="Contribution margin per order (₹)")
    return style_fig(fig, title="Chart 1 · Contribution Margin per Order by City")


def bar_store_drill(d_sl, f, city):
    sub = d_sl[d_sl["city"] == city]
    g = sub.groupby("store_id").agg(margin=("contribution_margin", "mean"), orders=("order_id", "size")).reset_index()
    net = f[(f["since_launch"] == 1) & f["status"].isin(["DELIVERED", "REFUNDED"]) & (f["city"] == city)]
    g["net_gmv"] = g["store_id"].map(net.groupby("store_id")["gmv"].sum()).fillna(0)
    g = g.sort_values("margin", ascending=False)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=g["store_id"], y=g["margin"], name="Margin per order (₹)",
                         marker_color=[GREEN if v >= 0 else RED for v in g["margin"]],
                         text=[inr(v, 1) for v in g["margin"]], textposition="outside"), secondary_y=False)
    fig.add_trace(go.Scatter(x=g["store_id"], y=g["net_gmv"] / 1e5, name="Net GMV (₹ lakh)", mode="lines+markers",
                             line=dict(color=NAVY, width=2), marker=dict(size=8)), secondary_y=True)
    fig.add_hline(y=0, line_color=NAVY, line_width=1)
    fig.update_yaxes(title="Margin per order (₹)", secondary_y=False)
    fig.update_yaxes(title="Net GMV (₹ lakh)", secondary_y=True, showgrid=False)
    return style_fig(fig, title=f"Drill-down · Stores in {city}"), g


def bar_hour_band(d_sl):
    g = d_sl.groupby("hour_band").agg(margin=("contribution_margin", "mean"), orders=("order_id", "size")).reindex(HOUR_BANDS).dropna(subset=["orders"]).reset_index()
    colors = [RED if b == "00-03 Night" else TEAL for b in g["hour_band"]]
    fig = go.Figure(go.Bar(x=g["hour_band"], y=g["margin"], marker_color=colors,
                          text=[inr(v) for v in g["margin"]], textposition="outside",
                          customdata=g["orders"],
                          hovertemplate="%{x}<br>Margin/order: ₹%{y:.2f}<br>Delivered orders: %{customdata:,}<extra></extra>"))
    fig.add_hline(y=0, line_color=NAVY, line_width=1)
    fig.update_yaxes(title="Contribution margin per order (₹)")
    return style_fig(fig, title="Chart 2 · Contribution Margin per Order by Hour Band")


def bar_hour_drill(d_sl):
    g = d_sl.groupby("order_hour").agg(margin=("contribution_margin", "mean"), orders=("order_id", "size"),
                                       night_share=("day_part", lambda s: (s == "Night").mean())).reindex(range(24)).reset_index()
    colors = [RED if (ns or 0) > 0.5 else TEAL for ns in g["night_share"]]
    fig = go.Figure(go.Bar(x=g["order_hour"], y=g["margin"], marker_color=colors,
                          customdata=np.stack([g["orders"].fillna(0)], axis=-1),
                          hovertemplate="Hour %{x}:00<br>Margin/order: ₹%{y:.2f}<br>Delivered orders: %{customdata[0]:,.0f}<extra></extra>"))
    fig.add_hline(y=0, line_color=NAVY, line_width=1)
    fig.update_xaxes(title="Order hour (IST)", dtick=1)
    fig.update_yaxes(title="Contribution margin per order (₹)")
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color=RED, name="Mostly Night orders"))
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color=TEAL, name="Day orders"))
    return style_fig(fig, title="Drill-down · Contribution Margin per Order by Hour (0–23)")


def line_weekly(f):
    d_all = delivered(f)
    wk = pd.DataFrame({"delivered": d_all.groupby("order_week").size()})
    net = f[f["status"].isin(["DELIVERED", "REFUNDED"])].groupby("order_week")["gmv"].sum()
    night = d_all[d_all["day_part"] == "Night"].groupby("order_week").size()
    wk["net_gmv"] = net
    wk["night_share"] = night / wk["delivered"]
    wk = wk.fillna({"night_share": 0}).sort_index().reset_index()
    wk = wk[wk["delivered"] > 0]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=wk["order_week"], y=wk["net_gmv"] / 1e7, name="Net GMV (₹ Cr)", mode="lines+markers",
                             line=dict(color=BLUE, width=3), marker=dict(size=7)), secondary_y=False)
    fig.add_trace(go.Scatter(x=wk["order_week"], y=wk["night_share"] * 100, name="Night order share (%)", mode="lines+markers",
                             line=dict(color=RED, width=2, dash="dot"), marker=dict(size=6)), secondary_y=True)
    if LAUNCH_WEEK in set(wk["order_week"]):
        fig.add_vline(x=LAUNCH_WEEK, line_dash="dash", line_color=GREY)
        fig.add_annotation(x=LAUNCH_WEEK, y=1.06, yref="paper", text="Night launch", showarrow=False, font=dict(color=GREY))
    fig.update_yaxes(title="Net GMV (₹ Cr)", secondary_y=False)
    fig.update_yaxes(title="Night order share (%)", secondary_y=True, showgrid=False, rangemode="tozero")
    fig.update_xaxes(title="Order week (week starting)")
    return style_fig(fig, height=400, title="Chart 3 · Weekly Net GMV & Night Order Share"), wk


def novelty_chart(wk):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=wk["order_week"], y=wk["control"], name="Control", mode="lines+markers",
                             line=dict(color=GREY, width=3)))
    fig.add_trace(go.Scatter(x=wk["order_week"], y=wk["free_delivery"], name="Free delivery", mode="lines+markers",
                             line=dict(color=TEAL, width=3)))
    for _, r in wk.iterrows():
        if pd.notna(r["lift"]):
            fig.add_annotation(x=r["order_week"], y=max(r["control"], r["free_delivery"]), yshift=16,
                               text=f"{r['lift'] * 100:+.1f}%", showarrow=False, font=dict(size=11, color=NAVY))
    fig.update_yaxes(title="Night orders per assigned user", rangemode="tozero")
    fig.update_xaxes(title="Order week (week starting)")
    return style_fig(fig, height=400, title="Weekly night orders per assigned user (labels = lift vs control)")


# ----------------------------------------------------------------------------- UI
CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.kpi-card {background: #ffffff; border: 1px solid #E3E8F0; border-top: 4px solid #0E8A8A;
  border-radius: 12px; padding: 12px 10px; box-shadow: 0 1px 3px rgba(31,42,68,.06);
  height: 148px; display: flex; flex-direction: column; justify-content: space-between;}
.kpi-label {font-size: 0.68rem; color: #5B667A; font-weight: 700; text-transform: uppercase; letter-spacing: .02em; white-space: nowrap;}
.kpi-value {font-size: 1.45rem; font-weight: 700; color: #1F2A44; line-height: 1.2; white-space: nowrap;}
.kpi-caption {font-size: 0.72rem; color: #6B7689; line-height: 1.3;}
.hero {background: linear-gradient(90deg, #1F2A44 0%, #2E4374 100%); color: white; padding: 18px 22px;
  border-radius: 14px; margin-bottom: 14px;}
.hero h1 {color: white; font-size: 1.7rem; margin: 0;}
.hero p {color: #D6DDEA; margin: 4px 0 0 0; font-size: 0.95rem;}
</style>
"""


def kpi_card(label, value, caption=""):
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-caption">{caption}</div></div>',
        unsafe_allow_html=True,
    )


def sidebar_filters(orders):
    st.sidebar.header("Filters")
    cities = st.sidebar.multiselect("City", CITIES, default=CITIES)
    bands = st.sidebar.multiselect("Hour Band", HOUR_BANDS, default=HOUR_BANDS)
    weeks_all = sorted(orders["order_week"].unique())
    weeks = st.sidebar.multiselect("Order Week (week starting)", weeks_all, default=weeks_all,
                                   help="Includes the 23 Nov 2026 stub week, which only has refunds of earlier orders.")
    groups = st.sidebar.multiselect("Experiment Group", GROUPS, default=GROUPS,
                                    format_func=lambda g: GROUP_LABEL[g])
    st.sidebar.caption("Leave a filter empty to include everything.")
    st.sidebar.divider()
    st.sidebar.markdown(
        "**Definitions**  \n"
        "- *Night* = night-service orders (Day Part = Night)  \n"
        "- *Since launch* = orders from 28 Sep 2026  \n"
        "- *Net GMV* = delivered GMV − refunded GMV  \n"
        "- *Margin* = contribution margin incl. allocated store-night cost"
    )
    return (cities or CITIES, bands or HOUR_BANDS, weeks or weeks_all, groups or GROUPS)


def render_kpis(k):
    cols = st.columns(6)
    with cols[0]:
        kpi_card("Delivered Orders", num(k["delivered_all"]), f"All weeks · {num(k['delivered_since_launch'])} since launch")
    with cols[1]:
        kpi_card("Net GMV", crore(k["net_gmv"]), f"{inr(k['net_gmv'])} since launch")
    with cols[2]:
        kpi_card("AOV", inr(k["aov"]), f"Since launch · Day {inr(k['aov_day'])} | Night {inr(k['aov_night'])}")
    with cols[3]:
        kpi_card("Margin per Order", inr(k["margin_per_order"]),
                 f"Since launch · Day {inr(k['margin_day'])} | Night {inr(k['margin_night'])}")
    with cols[4]:
        kpi_card("Night Repeat Rate", pct(k["night_repeat_rate"]), "Night customers with 2+ night orders")
    with cols[5]:
        kpi_card("On-Time %", pct(k["on_time"]), f"Since launch · Day {pct(k['on_time_day'])} | Night {pct(k['on_time_night'])}")


def tab_overview(f, stores):
    d_sl = since_launch(delivered(f))
    if d_sl.empty:
        st.info("No delivered orders since launch for this filter selection.")
        return
    left, right = st.columns(2)
    with left:
        st.plotly_chart(bar_margin_by_city(d_sl), width="stretch")
        avail = [c for c in CITIES if c in set(d_sl["city"])]
        city = st.selectbox("Drill down into a city's stores", avail, key="drill_city")
        fig, g = bar_store_drill(d_sl, f, city)
        st.plotly_chart(fig, width="stretch")
        with st.expander(f"Store table · {city}"):
            t = g.merge(stores[["store_id", "night_enabled"]], on="store_id", how="left")
            t = t.rename(columns={"store_id": "Store", "margin": "Margin per order", "orders": "Delivered orders",
                                  "net_gmv": "Net GMV", "night_enabled": "Night enabled"})
            st.dataframe(t.style.format({"Margin per order": "₹{:.2f}", "Delivered orders": "{:,.0f}", "Net GMV": "₹{:,.2f}"}),
                         hide_index=True, width="stretch")
    with right:
        drill = st.toggle("Drill down to individual hours (0–23)", value=False, key="drill_hour")
        st.plotly_chart(bar_hour_drill(d_sl) if drill else bar_hour_band(d_sl), width="stretch")
        night_city = (d_sl[d_sl["day_part"] == "Night"].groupby("city")["contribution_margin"].mean()
                      .sort_values().rename("Night margin per order").reset_index())
        st.markdown("**Night margin per order by city** (since launch)")
        st.dataframe(night_city.style.format({"Night margin per order": "₹{:.2f}"}), hide_index=True, width="stretch")

    fig, _ = line_weekly(f)
    st.plotly_chart(fig, width="stretch")

    st.markdown("### Day vs Night summary (since launch)")
    t = day_night_table(f)
    st.dataframe(
        t.style.format({"Delivered orders": "{:,.0f}", "Share of orders": "{:.2%}", "AOV": "₹{:.2f}",
                        "On-time %": "{:.2%}", "Margin per order": "₹{:.2f}", "Refund rate": "{:.2%}"}, na_rep="–"),
        hide_index=True, width="stretch",
    )
    st.caption("Refund rate = refunded GMV ÷ delivered GMV, with refunds dated by the original order time.")


def fmt_p(p):
    if p is None or np.isnan(p):
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def tab_experiment(f, assign, groups, filtered_note):
    s = experiment_summary(f, assign, groups)
    c, t = s["groups"]["control"], s["groups"]["free_delivery"]
    test = s["test"]
    if filtered_note:
        st.info(filtered_note)
    cols = st.columns(4)
    with cols[0]:
        kpi_card("Control · night orders / user", num(c["night_orders_per_user"], 2),
                 f"{num(c['night_orders'])} night orders ÷ {num(c['users'])} users")
    with cols[1]:
        kpi_card("Free delivery · night orders / user", num(t["night_orders_per_user"], 2),
                 f"{num(t['night_orders'])} night orders ÷ {num(t['users'])} users")
    with cols[2]:
        kpi_card("Lift", f"{s['lift'] * 100:+.1f}%" if pd.notna(s["lift"]) else "–", "Free delivery vs control")
    with cols[3]:
        sig = "Significant" if pd.notna(test["p"]) and test["p"] < 0.05 else "Not significant"
        kpi_card("Welch t-test p-value", fmt_p(test["p"]), f"{sig} at 5% · t = {test['t']:.2f}" if pd.notna(test["p"]) else "")

    st.markdown("### Statistical significance (night orders per assigned user)")
    st.markdown(
        f"- Difference (free delivery − control): **{test['diff']:+.4f}** night orders per user  \n"
        f"- 95% confidence interval: **[{test['ci_low']:+.4f}, {test['ci_high']:+.4f}]** "
        f"(relative: [{test['ci_low'] / c['night_orders_per_user'] * 100:+.1f}%, {test['ci_high'] / c['night_orders_per_user'] * 100:+.1f}%])  \n"
        f"- Welch t = **{test['t']:.2f}**, df = {test['df']:,.0f}, p = **{test['p']:.2e}**"
        if pd.notna(test["p"]) and c["night_orders_per_user"] else "Not enough data for the test."
    )
    st.caption("Every assigned user is counted, including users with zero night orders, so the denominator is all 42,000 assigned users when unfiltered.")

    st.markdown("### Group comparison")
    rows = [
        ("Assigned users", num(c["users"]), num(t["users"]), ""),
        ("Night orders (delivered, since launch)", num(c["night_orders"]), num(t["night_orders"]), ""),
        ("Night orders per assigned user", f"{c['night_orders_per_user']:.4f}", f"{t['night_orders_per_user']:.4f}", f"{s['lift'] * 100:+.1f}%"),
        ("Night conversion (≥1 night order)", pct(c["night_conversion"]), pct(t["night_conversion"]),
         f"{(t['night_conversion'] - c['night_conversion']) * 100:+.2f} pp"),
        ("Users with 2+ night orders", pct(c["night_repeat_users"]), pct(t["night_repeat_users"]),
         f"{(t['night_repeat_users'] - c['night_repeat_users']) * 100:+.2f} pp"),
        ("Any-order conversion (≥1 delivered order)", pct(c["any_order_conversion"]), pct(t["any_order_conversion"]),
         f"{(t['any_order_conversion'] - c['any_order_conversion']) * 100:+.2f} pp"),
        ("AOV (all delivered)", inr(c["aov"]), inr(t["aov"]), inr(t["aov"] - c["aov"])),
        ("Margin per order (all delivered)", inr(c["margin_per_order"]), inr(t["margin_per_order"]), inr(t["margin_per_order"] - c["margin_per_order"])),
        ("Night AOV", inr(c["night_aov"]), inr(t["night_aov"]), inr(t["night_aov"] - c["night_aov"])),
        ("Night margin per order", inr(c["night_margin_per_order"]), inr(t["night_margin_per_order"]),
         inr(t["night_margin_per_order"] - c["night_margin_per_order"])),
        ("Contribution margin per assigned user", inr(c["margin_per_user"]), inr(t["margin_per_user"]), inr(t["margin_per_user"] - c["margin_per_user"])),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Metric", "Control", "Free delivery", "Difference"]), hide_index=True, width="stretch")
    ct = s["conversion_test"]
    st.caption(
        f"Night conversion difference: {ct['diff'] * 100:+.2f} pp (95% CI {ct['ci_low'] * 100:+.2f} to {ct['ci_high'] * 100:+.2f} pp, p = {fmt_p(ct['p'])}). "
        f"Margin per order difference: {inr(s['margin_test']['diff'])} (p = {fmt_p(s['margin_test']['p'])}); "
        f"night margin per order difference: {inr(s['night_margin_test']['diff'])} (p = {fmt_p(s['night_margin_test']['p'])})."
    )

    st.markdown("### Novelty check: weekly lift")
    wk = weekly_experiment(f, assign, groups)
    st.plotly_chart(novelty_chart(wk), width="stretch")
    show = wk.rename(columns={"order_week": "Order week", "control": "Control", "free_delivery": "Free delivery", "lift": "Lift"})
    st.dataframe(show.style.format({"Control": "{:.4f}", "Free delivery": "{:.4f}", "Lift": "{:+.1%}"}, na_rep="–"),
                 hide_index=True, width="stretch")


QUESTIONS = [
    ("1", "How many delivered orders are there across all 16 weeks?", "316,981"),
    ("2", "Net GMV by city since launch (ranked)", "Bengaluru ₹3,21,19,888.75 · Mumbai ₹2,91,61,024.59 · Gurugram ₹1,70,13,914.02 · Hyderabad ₹1,68,12,980.89"),
    ("3", "Night order share since launch", "16.89%"),
    ("4", "AOV since launch: Night vs Day", "Night ₹475.08 · Day ₹575.30"),
    ("5", "On-time % since launch: Night vs Day", "Night 80.31% · Day 66.58%"),
    ("6", "Contribution margin per order since launch: Night vs Day", "Night -₹21.52 · Day ₹97.17"),
    ("7", "Which city has the most negative night margin per order?", "Hyderabad (-₹52.14), then Gurugram (-₹50.65), Mumbai (-₹9.41), Bengaluru (-₹1.77)"),
    ("8", "Night repeat rate since launch", "85.72%"),
    ("9", "Refund rate (refunded GMV / GMV) since launch: Night vs Day", "Night 2.72% · Day 1.81%"),
    ("10", "Duplicate order rows removed from the raw orders file", "3,702 (3,562 excluding 123 refund and 17 test rows)"),
    ("11", "Raw rows with UTC timestamps", "102,224"),
    ("12", "Experiment: night orders per assigned user and lift", "Free delivery 0.75 · Control 0.65 · Lift +14.9%"),
]


def tab_questions(f):
    st.markdown("### All 12 assignment questions")
    st.caption("Answers are the verified since-launch results (not affected by the sidebar filters). st.caption("Answers are the verified since-launch results (not affected by the sidebar filters).")")
    q = pd.DataFrame(QUESTIONS, columns=["#", "Question", "Answer"])
    st.dataframe(q, hide_index=True, width="stretch", height=460)

    st.markdown("### Live check from the dashboard data (current filters)")
    k = compute_kpis(f)
    city = net_gmv_by_city(f)
    live = [
        ("1", "Delivered orders (all weeks in filter)", num(k["delivered_all"])),
        ("2", "Net GMV by city since launch", " · ".join(f"{c} {inr(v)}" for c, v in city.items())),
        ("3", "Night order share since launch", pct(k["night_share"])),
        ("4", "AOV Night / Day", f"{inr(k['aov_night'])} / {inr(k['aov_day'])}"),
        ("5", "On-time Night / Day", f"{pct(k['on_time_night'])} / {pct(k['on_time_day'])}"),
        ("6", "Margin per order Night / Day", f"{inr(k['margin_night'])} / {inr(k['margin_day'])}"),
        ("8", "Night repeat rate", pct(k["night_repeat_rate"])),
        ("9", "Refund rate Night / Day", f"{pct(k['refund_rate_night'])} / {pct(k['refund_rate_day'])}"),
    ]
    st.dataframe(pd.DataFrame(live, columns=["#", "Metric", "Value"]), hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="Zippto Night Owl Dashboard", page_icon="🦉", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    orders, assign, stores = load_data()

    st.markdown(
        '<div class="hero"><h1>🦉 Zippto Night Owl · Executive Dashboard</h1>'
        '<p>Night delivery performance, unit economics and the free-delivery experiment · Aug–Nov 2026 · Night launch 28 Sep 2026</p></div>',
        unsafe_allow_html=True,
    )

    cities, bands, weeks, groups = sidebar_filters(orders)
    f = apply_filters(orders, cities, bands, weeks, groups)
    render_kpis(compute_kpis(f))
    st.write("")

    t1, t2, t3 = st.tabs(["📊 Overview & Unit Economics", "🧪 Experiment Readout", "📋 12 Questions Summary"])
    with t1:
        tab_overview(f, stores)
    with t2:
        notes = []
        if set(bands) != set(HOUR_BANDS):
            notes.append("An Hour Band filter is active, so night-order counts only include the selected bands.")
        if set(cities) != set(CITIES):
            notes.append("A City filter is active: night orders are limited to the selected cities, while the denominator stays all assigned users.")
        if len(groups) < 2:
            notes.append("Only one experiment group is selected, so the comparison and significance test are not meaningful.")
        tab_experiment(f, assign, groups, " ".join(notes))
    with t3:
        tab_questions(f)


if __name__ == "__main__":
    main()
