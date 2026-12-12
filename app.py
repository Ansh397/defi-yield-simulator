"""DeFi Yield & Risk Simulator — Interactive Streamlit & Plotly Dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import io
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data_fetcher import fetch_all_protocol_data, fetch_historical_prices
from src.models import (
    assign_protocol_risk_score,
    calculate_annualized_volatility,
    calculate_concentrated_il_approx,
    calculate_impermanent_loss,
    calculate_lp_portfolio_volatility,
    calculate_sharpe_ratio,
    simulate_liquidity_pool,
    simulate_staking_or_lending,
    simulate_yield_farming,
)

st.set_page_config(
    page_title="DeFi Yield & Risk Simulator",
    page_icon="📊",
    layout="wide",
)

DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class StrategyOption:
    """Metadata mapping a sidebar dropdown label to a live protocol snapshot record."""

    label: str
    protocol: str
    chain: str
    asset: str
    kind: str  # "staking_lending", "farming", or "lp"
    category: str
    is_stablecoin_only: bool


STRATEGY_OPTIONS: tuple[StrategyOption, ...] = (
    StrategyOption(
        label="Lido — Ethereum — ETH Liquid Staking (stETH)",
        protocol="Lido",
        chain="Ethereum",
        asset="ETH (stETH)",
        kind="staking_lending",
        category="Liquid Staking",
        is_stablecoin_only=False,
    ),
    StrategyOption(
        label="Aave V3 — Ethereum — USDC Lending",
        protocol="Aave V3",
        chain="Ethereum",
        asset="USDC",
        kind="staking_lending",
        category="Lending",
        is_stablecoin_only=True,
    ),
    StrategyOption(
        label="Aave V3 — Ethereum — WETH Lending",
        protocol="Aave V3",
        chain="Ethereum",
        asset="WETH",
        kind="staking_lending",
        category="Lending",
        is_stablecoin_only=False,
    ),
    StrategyOption(
        label="Aave V3 — Polygon — Native USDC Lending",
        protocol="Aave V3",
        chain="Polygon",
        asset="USDC (Native)",
        kind="staking_lending",
        category="Lending",
        is_stablecoin_only=True,
    ),
    StrategyOption(
        label="Aave V3 — Polygon — WETH Lending",
        protocol="Aave V3",
        chain="Polygon",
        asset="WETH",
        kind="staking_lending",
        category="Lending",
        is_stablecoin_only=False,
    ),
    StrategyOption(
        label="Compound V3 — Ethereum — USDC Lending + COMP Farming",
        protocol="Compound V3",
        chain="Ethereum",
        asset="USDC",
        kind="farming",
        category="Yield Farming",
        is_stablecoin_only=True,
    ),
    StrategyOption(
        label="Uniswap V3 — Ethereum — WETH / USDC (0.05% LP)",
        protocol="Uniswap V3",
        chain="Ethereum",
        asset="WETH / USDC (0.05%)",
        kind="lp",
        category="Liquidity Pool",
        is_stablecoin_only=False,
    ),
    StrategyOption(
        label="Uniswap V3 — Polygon — WETH / USDC.e (0.05% LP)",
        protocol="Uniswap V3",
        chain="Polygon",
        asset="WETH / USDC.e (0.05%)",
        kind="lp",
        category="Liquidity Pool",
        is_stablecoin_only=False,
    ),
)

OPTION_BY_LABEL: dict[str, StrategyOption] = {opt.label: opt for opt in STRATEGY_OPTIONS}

COMPARISON_DISPLAY_COLUMNS: list[str] = [
    "Protocol",
    "Chain",
    "Strategy",
    "Asset",
    "Live Base APY/APR (%)",
    "Live Reward APR (%)",
    "Projected Final Value (USD)",
    "Net ROI (%)",
    "Annualized Volatility (%)",
    "Sharpe Ratio",
    "Protocol TVL ($B)",
    "Risk Score (1-10)",
]


@st.cache_data(ttl=600, show_spinner="Fetching live DeFi protocol yields...")
def load_protocol_data(force_refresh: bool = False) -> dict[str, Any]:
    """Load protocol yield & TVL snapshot with 10-minute Streamlit cache."""
    return fetch_all_protocol_data(force_refresh=force_refresh)


@st.cache_data(ttl=600, show_spinner="Loading 180-day token price history...")
def load_historical_prices(force_refresh: bool = False) -> pd.DataFrame:
    """Load 180-day historical token prices with 10-minute Streamlit cache."""
    return fetch_historical_prices(days=180, force_refresh=force_refresh)


def _find_strategy_record(
    snapshot: dict[str, Any],
    option: StrategyOption,
) -> dict[str, Any]:
    """Locate the matching protocol record inside the fetched snapshot."""
    for rec in snapshot.get("strategies", []):
        if (
            rec.get("protocol") == option.protocol
            and rec.get("chain") == option.chain
            and rec.get("asset") == option.asset
        ):
            return rec
    raise KeyError(
        f"Strategy not found in snapshot: {option.protocol} / {option.chain} / {option.asset}"
    )


def _format_utc_timestamp(iso_str: str | None) -> str:
    """Format an ISO-8601 UTC timestamp cleanly for banner and table display."""
    if not iso_str:
        return "Unknown"
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return iso_str


def _render_status_banner(snapshot: dict[str, Any]) -> None:
    """Render top data freshness banner and live refresh button."""
    data_source = snapshot.get("data_source", "Cached")
    fetched_label = _format_utc_timestamp(snapshot.get("fetched_at"))

    col_banner, col_btn = st.columns([5, 1])
    with col_banner:
        if data_source == "Live":
            st.success(f"**Live On-Chain & API Data** — Last updated: `{fetched_label}`")
        else:
            st.warning(
                f"**Cached Fallback Mode** (`{data_source}`) — Snapshot timestamp: `{fetched_label}`"
            )
    with col_btn:
        if st.button("Refresh Live Data", width="stretch"):
            st.cache_data.clear()
            st.session_state["force_live_refresh"] = True
            st.rerun()


def _render_sidebar() -> dict[str, Any]:
    """Render sidebar simulation controls and return user-selected parameters."""
    st.sidebar.header("Simulation Controls")

    selected_label = st.sidebar.selectbox(
        "Strategy / Protocol",
        options=[opt.label for opt in STRATEGY_OPTIONS],
        help="Choose a DeFi protocol, blockchain network, and yield strategy.",
    )
    option = OPTION_BY_LABEL[selected_label]

    principal = st.sidebar.number_input(
        "Investment Amount (USD)",
        min_value=100.0,
        max_value=1_000_000.0,
        value=1000.0,
        step=100.0,
        help="Initial USD capital deposited into the strategy.",
    )

    days = st.sidebar.slider(
        "Investment Horizon (Days)",
        min_value=30,
        max_value=365,
        value=180,
        step=5,
        help="Holding period in days used to project compounding, rewards, and fees.",
    )

    price_change_pct = st.sidebar.slider(
        "Expected Volatile Token Price Change (%)",
        min_value=-50,
        max_value=200,
        value=0,
        step=5,
        help=(
            "Assumed percentage change in the volatile asset price (e.g., ETH/WETH) "
            "from entry to exit."
        ),
    )

    if option.is_stablecoin_only:
        st.sidebar.caption(
            "Note: For stablecoin-only deposits (USDC), the underlying token price ratio stays ~1.0x."
        )

    comp_price_change_pct = 0
    if option.kind == "farming":
        comp_price_change_pct = st.sidebar.slider(
            "Expected COMP Reward Token Price Change (%)",
            min_value=-50,
            max_value=100,
            value=0,
            step=5,
            help=(
                "Sensitivity check on the COMP governance reward token price over "
                "your investment horizon."
            ),
        )

    risk_free_rate_pct = st.sidebar.slider(
        "Risk-Free Rate (US T-Bill Benchmark %)",
        min_value=0.0,
        max_value=10.0,
        value=4.0,
        step=0.25,
        help="Annualized benchmark yield (such as US Treasury Bills) used for Sharpe ratio.",
    )

    if st.session_state.get("last_selected_chain") != option.chain:
        st.session_state["gas_fee_usd"] = 15.0 if option.chain == "Ethereum" else 0.10
        st.session_state["last_selected_chain"] = option.chain

    gas_fee_usd = st.sidebar.number_input(
        "Estimated Gas Fee (USD)",
        min_value=0.0,
        max_value=500.0,
        step=0.5,
        key="gas_fee_usd",
        help="Estimated round-trip network transaction cost (auto-defaults by chain).",
    )

    concentrated = False
    range_pct = 0.50
    if option.kind == "lp":
        st.sidebar.divider()
        concentrated = st.sidebar.checkbox(
            "Model Concentrated Liquidity Range (Educational Approximation)",
            value=False,
            help=(
                "Approximates Uniswap V3 capital efficiency and amplified impermanent loss "
                "within a symmetric price band."
            ),
        )
        if concentrated:
            range_width_pct = st.sidebar.slider(
                "Price Range Width (+/- %)",
                min_value=10,
                max_value=80,
                value=50,
                step=5,
                format="±%d%%",
                help="Symmetric price corridor around entry price before position exits range.",
            )
            range_pct = range_width_pct / 100.0

    return {
        "option": option,
        "principal": float(principal),
        "days": int(days),
        "price_ratio": 1.0 if option.is_stablecoin_only else 1.0 + (price_change_pct / 100.0),
        "volatile_price_change_pct": price_change_pct,
        "comp_price_ratio": 1.0 + (comp_price_change_pct / 100.0),
        "risk_free_rate": risk_free_rate_pct / 100.0,
        "gas_fee": float(gas_fee_usd),
        "concentrated": concentrated,
        "range_pct": range_pct,
    }


def _run_strategy_simulation(
    option: StrategyOption,
    record: dict[str, Any],
    principal: float,
    days: int,
    price_ratio: float,
    comp_price_ratio: float,
    gas_fee: float,
    concentrated: bool = False,
    range_pct: float = 0.50,
) -> dict[str, Any]:
    """Run the matching quantitative simulation model for any strategy option."""
    if option.kind == "staking_lending":
        sim = simulate_staking_or_lending(
            principal=principal,
            apy=float(record["apy"]),
            days=days,
            price_ratio=price_ratio,
            gas_fee=gas_fee,
        )
        sim["effective_rate_label"] = "Effective APY"
        sim["effective_rate"] = float(record["apy"])
        sim["il_display"] = "0.00% (No IL)"
        sim["il_delta"] = None
        return sim

    if option.kind == "farming":
        base_apy = float(record.get("base_apy", record["apy"]))
        reward_apr = float(record.get("comp_reward_apr", record.get("reward_apr", 0.0)))
        sim = simulate_yield_farming(
            principal=principal,
            base_apy=base_apy,
            reward_apr=reward_apr,
            days=days,
            base_price_ratio=1.0,
            reward_price_ratio=comp_price_ratio,
            gas_fee=gas_fee,
        )
        sim["effective_rate_label"] = "Effective Total APY"
        sim["effective_rate"] = float(record.get("total_apy", record["apy"]))
        sim["il_display"] = "0.00% (No IL)"
        sim["il_delta"] = None
        return sim

    fee_apr = float(record.get("fee_apr", record["apy"]))
    sim = simulate_liquidity_pool(
        principal=principal,
        fee_apr=fee_apr,
        days=days,
        price_ratio=price_ratio,
        gas_fee=gas_fee,
        concentrated=concentrated,
        range_pct=range_pct,
    )
    sim["effective_rate_label"] = "Pool Fee APR (24h Ann.)"
    sim["effective_rate"] = fee_apr
    sim["il_display"] = f"{sim['il_pct'] * 100:.2f}%"
    sim["il_delta"] = f"${sim['il_usd']:,.2f} vs HODL"
    return sim


def _compute_strategy_volatility(
    option: StrategyOption,
    prices_df: pd.DataFrame,
) -> tuple[float, str, str]:
    """Compute 180-day annualized volatility and return (vol, primary_token, label)."""
    if option.kind == "lp":
        if "ETH" in prices_df.columns and "USDC" in prices_df.columns:
            vol = calculate_lp_portfolio_volatility(prices_df["ETH"], prices_df["USDC"])
        else:
            vol = 0.0
        return vol, "ETH", "50/50 ETH + USDC LP (180d)"

    if option.is_stablecoin_only:
        vol = calculate_annualized_volatility(prices_df["USDC"]) if "USDC" in prices_df else 0.0
        return vol, "USDC", "USDC (180d)"

    vol = calculate_annualized_volatility(prices_df["ETH"]) if "ETH" in prices_df else 0.0
    return vol, "ETH", "ETH (180d)"


def _build_roi_chart(daily_df: pd.DataFrame, strategy_name: str) -> go.Figure:
    """Build interactive Plotly comparison chart for Strategy vs. HODL."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily_df["day"],
            y=daily_df["strategy_value"],
            mode="lines",
            name="DeFi Strategy Value (USD)",
            line={"color": "#0F766E", "width": 3},
            hovertemplate="Day %{x}<br>Strategy: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["day"],
            y=daily_df["hodl_value"],
            mode="lines",
            name="Simply Holding (HODL) (USD)",
            line={"color": "#64748B", "width": 2, "dash": "dash"},
            hovertemplate="Day %{x}<br>HODL: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Projected Portfolio Trajectory: {strategy_name}",
        xaxis_title="Day",
        yaxis_title="Portfolio Value (USD)",
        hovermode="x unified",
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        yaxis_tickprefix="$",
        yaxis_tickformat=",.2f",
    )
    return fig


def _render_executive_takeaway(
    option: StrategyOption,
    record: dict[str, Any],
    sim: dict[str, Any],
    params: dict[str, Any],
) -> None:
    """Render a plain-English takeaway comparing strategy performance against HODL."""
    final_val = sim["final_value"]
    hodl_val = sim["hodl_final_value"]
    diff_vs_hodl = final_val - hodl_val
    gas_fee = params["gas_fee"]
    days = params["days"]

    verdict = (
        f"**beat passive HODL by ${diff_vs_hodl:,.2f}**"
        if diff_vs_hodl > 0
        else f"**trailed passive HODL by ${abs(diff_vs_hodl):,.2f}**"
        if diff_vs_hodl < 0
        else "**matched passive HODL**"
    )

    lines = [
        f"Over **{days} days** on **{option.chain} ({option.protocol})**, this strategy {verdict} "
        f"after deducting **${gas_fee:,.2f}** in estimated gas fees "
        f"(projected final value **${final_val:,.2f}** vs. HODL **${hodl_val:,.2f}**)."
    ]

    if option.kind == "farming":
        base_yield = sim["base_yield_usd"]
        reward_yield = sim["reward_yield_usd"]
        comp_apr = float(record.get("comp_reward_apr", 0.0))
        reward_note = (
            " (note: live on-chain COMP supply emissions are currently 0.00%)"
            if comp_apr == 0
            else ""
        )
        lines.append(
            f"**Yield Breakdown:** Base USDC lending interest contributed **${base_yield:,.2f}**, "
            f"while uncompounded COMP token rewards contributed **${reward_yield:,.2f}**{reward_note}."
        )
    elif option.kind == "lp":
        lines.append(
            f"**LP Mechanics:** Estimated swap fees earned were **${sim['fees_earned']:,.2f}**, "
            f"while impermanent loss impact was **${sim['il_usd']:,.2f}** ({sim['il_pct'] * 100:.2f}%)."
        )
        if option.chain == "Polygon":
            lines.append(
                "**Token Note:** This Polygon Uniswap V3 pool uses **bridged PoS USDC.e** "
                "(`0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174`), unlike Aave V3 Polygon which uses native USDC."
            )
        if params["concentrated"] and not sim["in_range"]:
            lines.append(f"**Range Alert:** {sim['note']}")

    st.info("\n\n".join(lines))


def _render_tab_1(
    option: StrategyOption,
    record: dict[str, Any],
    sim: dict[str, Any],
    params: dict[str, Any],
) -> None:
    """Render Tab 1: ROI & Yield Simulator."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Projected Final Value",
        f"${sim['final_value']:,.2f}",
        delta=f"${sim['final_value'] - sim['hodl_final_value']:+,.2f} vs HODL",
    )
    c2.metric(
        "Net Profit (USD)",
        f"${sim['net_profit']:,.2f}",
        delta=f"Gas: -${params['gas_fee']:,.2f}",
        delta_color="off",
    )
    c3.metric(
        "Total ROI (%)",
        f"{sim['roi_pct'] * 100:.2f}%",
        delta=f"Ann: {sim['annualized_return'] * 100:.2f}%",
    )
    c4.metric(
        sim["effective_rate_label"],
        f"{sim['effective_rate'] * 100:.2f}%",
    )
    c5.metric(
        "Impermanent Loss (%)",
        sim["il_display"],
        delta=sim["il_delta"],
        delta_color="inverse" if sim["il_delta"] else "off",
    )

    fig = _build_roi_chart(sim["daily_df"], option.label)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Executive Takeaway")
    _render_executive_takeaway(option, record, sim, params)


def _build_il_curve_chart(
    selected_pct_change: float,
    concentrated: bool,
    range_pct: float,
) -> go.Figure:
    """Build interactive Plotly Impermanent Loss curve from -80% to +300% price change."""
    ratios = np.linspace(0.2, 4.0, 191)
    pct_changes = (ratios - 1.0) * 100.0
    v2_il_pct = np.array([calculate_impermanent_loss(float(r)) * 100.0 for r in ratios])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pct_changes,
            y=v2_il_pct,
            mode="lines",
            name="Standard 50/50 AMM IL",
            line={"color": "#2563EB", "width": 3},
            hovertemplate="Price Change: %{x:+.0f}%<br>IL: %{y:.2f}%<extra></extra>",
        )
    )

    benchmark_il = calculate_impermanent_loss(2.0) * 100.0
    fig.add_trace(
        go.Scatter(
            x=[100.0],
            y=[benchmark_il],
            mode="markers",
            name="Benchmark (+100% -> -5.72%)",
            marker={"color": "#F59E0B", "size": 10, "symbol": "diamond"},
            hovertemplate="Textbook 2.0x Move (+100%)<br>IL: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_annotation(
        x=100.0,
        y=benchmark_il,
        text="Benchmark: +100% price = -5.72% IL",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#F59E0B",
        ax=25,
        ay=-35,
        bgcolor="#1E293B",
        bordercolor="#F59E0B",
        borderpad=4,
        font={"color": "#F8FAFC", "size": 12},
    )

    user_ratio = max(0.2, 1.0 + selected_pct_change / 100.0)
    user_v2_il = calculate_impermanent_loss(user_ratio) * 100.0
    fig.add_trace(
        go.Scatter(
            x=[selected_pct_change],
            y=[user_v2_il],
            mode="markers",
            name=f"Selected Price Change ({selected_pct_change:+.0f}%)",
            marker={"color": "#DC2626", "size": 13, "line": {"color": "#FFFFFF", "width": 2}},
            hovertemplate="Your Scenario: %{x:+.0f}%<br>Standard 50/50 IL: %{y:.2f}%<extra></extra>",
        )
    )

    if concentrated:
        v3_il_pct = np.array(
            [calculate_concentrated_il_approx(float(r), range_pct)["il_v3"] * 100.0 for r in ratios]
        )
        fig.add_trace(
            go.Scatter(
                x=pct_changes,
                y=v3_il_pct,
                mode="lines",
                name=f"Concentrated V3 Approx (±{range_pct * 100:.0f}%)",
                line={"color": "#7C3AED", "width": 2.5, "dash": "dash"},
                hovertemplate="Price Change: %{x:+.0f}%<br>V3 Approx IL: %{y:.2f}%<extra></extra>",
            )
        )
        user_v3_il = calculate_concentrated_il_approx(user_ratio, range_pct)["il_v3"] * 100.0
        fig.add_trace(
            go.Scatter(
                x=[selected_pct_change],
                y=[user_v3_il],
                mode="markers",
                name="Selected Scenario (V3 Approx)",
                marker={"color": "#7C3AED", "size": 11, "symbol": "circle-open", "line": {"width": 3}},
                hovertemplate="Your Scenario: %{x:+.0f}%<br>V3 Approx IL: %{y:.2f}%<extra></extra>",
            )
        )

    fig.update_layout(
        title="Impermanent Loss Curve Across Relative Price Changes (-80% to +300%)",
        xaxis_title="Relative Token Price Change (%)",
        yaxis_title="Impermanent Loss (%)",
        template="plotly_white",
        hovermode="closest",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        xaxis_ticksuffix="%",
        yaxis_ticksuffix="%",
    )
    return fig


def _build_historical_price_vol_chart(
    prices_df: pd.DataFrame,
    primary_symbol: str,
    include_comp: bool = False,
) -> go.Figure:
    """Build 180-day daily price & 30-day rolling annualized volatility Plotly chart."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.58, 0.42],
        specs=[[{"secondary_y": include_comp}], [{"secondary_y": False}]],
        subplot_titles=(
            f"180-Day Daily Price History ({primary_symbol}"
            + (" & COMP Reward Token)" if include_comp else ")"),
            f"30-Day Rolling Annualized Volatility ({primary_symbol}, 365-day calendar)",
        ),
    )

    series = prices_df[primary_symbol].dropna()
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series.values,
            mode="lines",
            name=f"{primary_symbol} Price (USD)",
            line={"color": "#0F766E", "width": 2.5},
            hovertemplate="%{x|%Y-%m-%d}<br>" + primary_symbol + ": $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    if include_comp and "COMP" in prices_df.columns:
        comp_series = prices_df["COMP"].dropna()
        fig.add_trace(
            go.Scatter(
                x=comp_series.index,
                y=comp_series.values,
                mode="lines",
                name="COMP Price (USD, Right Axis)",
                line={"color": "#D97706", "width": 2, "dash": "dot"},
                hovertemplate="%{x|%Y-%m-%d}<br>COMP: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
        fig.update_yaxes(title_text="COMP (USD)", tickprefix="$", row=1, col=1, secondary_y=True)

    log_ret = np.log(series / series.shift(1))
    rolling_vol = (log_ret.rolling(window=30).std(ddof=1) * np.sqrt(DAYS_PER_YEAR)) * 100.0
    rolling_vol = rolling_vol.dropna()

    fig.add_trace(
        go.Scatter(
            x=rolling_vol.index,
            y=rolling_vol.values,
            mode="lines",
            name=f"{primary_symbol} 30d Rolling Vol (%)",
            line={"color": "#DC2626", "width": 2},
            fill="tozeroy",
            fillcolor="rgba(220, 38, 38, 0.12)",
            hovertemplate="%{x|%Y-%m-%d}<br>30d Rolling Vol: %{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text=f"{primary_symbol} (USD)", tickprefix="$", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Volatility (%)", ticksuffix="%", row=2, col=1)
    fig.update_xaxes(title_text="Date (UTC)", row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        height=560,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.04, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 70, "b": 20},
    )
    return fig


def _render_tab_2(
    option: StrategyOption,
    record: dict[str, Any],
    sim: dict[str, Any],
    prices_df: pd.DataFrame,
    params: dict[str, Any],
) -> None:
    """Render Tab 2: Risk & Impermanent Loss Lab."""
    raw_vol, primary_symbol, vol_label = _compute_strategy_volatility(option, prices_df)
    sharpe_info = calculate_sharpe_ratio(
        annual_return=sim["annualized_return"],
        annual_volatility=raw_vol,
        risk_free_rate=params["risk_free_rate"],
    )
    tvl_usd = float(record.get("protocol_tvl_usd") or 0.0)
    risk_info = assign_protocol_risk_score(
        protocol=option.protocol,
        strategy=str(record.get("strategy", option.category)),
        chain=option.chain,
        tvl_usd=tvl_usd,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Annualized Historical Volatility (180d)",
        f"{raw_vol * 100:.2f}%",
        delta=vol_label,
        delta_color="off",
    )
    floor_note = (
        "1.50% stablecoin floor applied"
        if sharpe_info["floor_applied"]
        else "Raw volatility used (>= 1.50%)"
    )
    k2.metric(
        "Effective Volatility Used in Sharpe",
        f"{sharpe_info['effective_volatility'] * 100:.2f}%",
        delta=floor_note,
        delta_color="off",
    )
    k3.metric(
        "Sharpe Ratio",
        f"{sharpe_info['sharpe_ratio']:.2f}",
        delta=f"Rf: {params['risk_free_rate'] * 100:.2f}%",
        delta_color="off",
    )
    k4.metric(
        "Protocol Risk Score",
        f"{risk_info['score']:.1f} / 10",
        delta=risk_info["label"],
        delta_color="off",
    )

    st.plotly_chart(
        _build_il_curve_chart(
            selected_pct_change=float(params["volatile_price_change_pct"]),
            concentrated=params["concentrated"],
            range_pct=params["range_pct"],
        ),
        width="stretch",
    )
    if option.kind != "lp":
        st.caption(
            "Educational reference: Single-asset staking and lending strategies experience 0.00% "
            "Impermanent Loss; the curve above shows the IL profile if you instead entered a 50/50 LP."
        )

    st.plotly_chart(
        _build_historical_price_vol_chart(
            prices_df=prices_df,
            primary_symbol=primary_symbol,
            include_comp=(option.kind == "farming"),
        ),
        width="stretch",
    )

    with st.expander("Standard Formulas vs. Modeling Assumptions", expanded=False):
        col_std, col_assump = st.columns(2)
        with col_std:
            st.markdown(
                """
**Standard Financial & DeFi Formulas (`[STANDARD FORMULA]`)**
- **APY Compounding:** `(1 + APR / n)^n - 1` (`n = 365` for Lido, `31,536,000` seconds/yr for Aave V3 & Compound V3).
- **Aave V3 RAY Conversion:** `APR = currentLiquidityRate / 10^27`.
- **Compound V3 Base + COMP Speed:** `base_apr = (getSupplyRate * 31,536,000) / 10^18`; `comp_apr = (speed / scale * 31,536,000 * COMP_USD) / total_supply_usd`.
- **Uniswap V3 Fee APR:** `(24h_volume * 0.0005 * 365) / pool_tvl_usd`.
- **50/50 AMM Impermanent Loss:** `(2 * sqrt(r)) / (1 + r) - 1`.
- **365-Day Log Volatility & Sharpe:** `std(ln(P_t / P_{t-1})) * sqrt(365)` and `(R_p - R_f) / sigma`.
                """
            )
        with col_assump:
            st.markdown(
                """
**Project Modeling Assumptions (`[PROJECT MODELING ASSUMPTION]`)**
- **1.5% Stablecoin Volatility Floor:** Prevents division by near-zero volatility on USDC strategies so Sharpe ratios remain interpretable.
- **4.0% Default US T-Bill Benchmark:** Default risk-free rate (adjustable via the sidebar).
- **Uncompounded Reward Claims:** Assumes Compound V3 COMP rewards accrue linearly without auto-compounding.
- **Symmetric Uniswap V3 Range Approximation:** Educational capital-efficiency multiplier `1 / (1 - sqrt(P_min / P_max))`; fee accrual drops when price exits `[P_min, P_max]`.
- **1–10 Heuristic Risk Rubric:** Combines TVL depth, strategy complexity, and chain settlement/bridge risk.
                """
            )
            st.markdown(f"**Selected Protocol Breakdown ({option.protocol} — {option.chain}):**")
            for factor in risk_info["breakdown"]:
                st.markdown(f"- {factor}")


def _build_comparison_dataframe(
    snapshot: dict[str, Any],
    prices_df: pd.DataFrame,
    params: dict[str, Any],
) -> pd.DataFrame:
    """Simulate all 8 live strategies under current sidebar assumptions."""
    selected_chain = params["option"].chain
    rows: list[dict[str, Any]] = []

    for opt in STRATEGY_OPTIONS:
        rec = _find_strategy_record(snapshot, opt)
        gas_fee = (
            params["gas_fee"]
            if opt.chain == selected_chain
            else (15.0 if opt.chain == "Ethereum" else 0.10)
        )
        price_ratio = 1.0 if opt.is_stablecoin_only else 1.0 + (params["volatile_price_change_pct"] / 100.0)

        sim = _run_strategy_simulation(
            option=opt,
            record=rec,
            principal=params["principal"],
            days=params["days"],
            price_ratio=price_ratio,
            comp_price_ratio=params["comp_price_ratio"],
            gas_fee=gas_fee,
            concentrated=params["concentrated"] if opt.kind == "lp" else False,
            range_pct=params["range_pct"],
        )

        raw_vol, _, _ = _compute_strategy_volatility(opt, prices_df)
        sharpe_info = calculate_sharpe_ratio(
            annual_return=sim["annualized_return"],
            annual_volatility=raw_vol,
            risk_free_rate=params["risk_free_rate"],
        )
        tvl_usd = float(rec.get("protocol_tvl_usd") or 0.0)
        risk_info = assign_protocol_risk_score(
            protocol=opt.protocol,
            strategy=str(rec.get("strategy", opt.category)),
            chain=opt.chain,
            tvl_usd=tvl_usd,
        )

        base_rate_pct = float(rec.get("base_apy", rec.get("apy", 0.0))) * 100.0
        reward_apr_pct = float(rec.get("comp_reward_apr", rec.get("reward_apr", 0.0))) * 100.0

        chain_short = "ETH" if opt.chain == "Ethereum" else "POL"
        proto_short = "Uni" if opt.protocol == "Uniswap V3" else opt.protocol.replace(" V3", "")
        asset_short = "LP" if opt.kind == "lp" else opt.asset.split()[0]
        chart_label = f"{proto_short} {chain_short} ({asset_short})"

        rows.append(
            {
                "Label": f"{opt.protocol} ({opt.chain} - {opt.asset})",
                "Chart Label": chart_label,
                "Protocol": opt.protocol,
                "Chain": opt.chain,
                "Strategy": opt.category,
                "Asset": opt.asset,
                "Live Base APY/APR (%)": round(base_rate_pct, 2),
                "Live Reward APR (%)": round(reward_apr_pct, 2),
                "Projected Final Value (USD)": round(sim["final_value"], 2),
                "Net ROI (%)": round(sim["roi_pct"] * 100.0, 2),
                "Projected Annualized Return (%)": round(sim["annualized_return"] * 100.0, 2),
                "Annualized Volatility (%)": round(raw_vol * 100.0, 2),
                "Effective Volatility (%)": round(sharpe_info["effective_volatility"] * 100.0, 2),
                "Sharpe Ratio": round(sharpe_info["sharpe_ratio"], 2),
                "Protocol TVL (USD)": tvl_usd,
                "Protocol TVL ($B)": round(tvl_usd / 1e9, 2),
                "Risk Score (1-10)": round(risk_info["score"], 1),
            }
        )

    return pd.DataFrame(rows)


def _assign_staggered_text_positions(comp_df: pd.DataFrame) -> pd.Series:
    """Assign non-overlapping Plotly text positions across points with similar volatility."""
    positions = pd.Series("top center", index=comp_df.index, dtype="object")
    grouped = comp_df.assign(_vol_bucket=comp_df["Effective Volatility (%)"].round(1)).groupby(
        "_vol_bucket"
    )
    for vol_bucket, group in grouped:
        ordered = group.sort_values("Projected Annualized Return (%)", ascending=False).index.tolist()
        horiz = "left" if float(vol_bucket) > 40.0 else "right"
        if len(ordered) == 1:
            positions.loc[ordered[0]] = "top center"
        elif len(ordered) == 2:
            positions.loc[ordered[0]] = f"top {horiz}"
            positions.loc[ordered[1]] = f"bottom {horiz}"
        else:
            positions.loc[ordered[0]] = f"top {horiz}"
            for mid_idx in ordered[1:-1]:
                positions.loc[mid_idx] = f"middle {horiz}"
            positions.loc[ordered[-1]] = f"bottom {horiz}"
    return positions


def _build_risk_return_scatter(comp_df: pd.DataFrame) -> go.Figure:
    """Build Risk vs. Return bubble scatter plot colored by strategy category."""
    plot_df = comp_df.copy()
    plot_df["Text Position"] = _assign_staggered_text_positions(plot_df)

    fig = px.scatter(
        plot_df,
        x="Effective Volatility (%)",
        y="Projected Annualized Return (%)",
        size="Protocol TVL (USD)",
        color="Strategy",
        text="Chart Label",
        custom_data=["Text Position"],
        size_max=48,
        hover_name="Label",
        hover_data={
            "Chart Label": False,
            "Text Position": False,
            "Protocol": True,
            "Chain": True,
            "Asset": True,
            "Projected Final Value (USD)": ":$,.2f",
            "Net ROI (%)": ":.2f",
            "Effective Volatility (%)": ":.2f",
            "Projected Annualized Return (%)": ":.2f",
            "Sharpe Ratio": ":.2f",
            "Protocol TVL ($B)": ":$,.2f",
            "Risk Score (1-10)": ":.1f",
            "Protocol TVL (USD)": False,
        },
        title="Risk vs. Return Across All 8 DeFi Strategies (Bubble Size = Protocol TVL)",
        template="plotly_white",
    )
    for trace in fig.data:
        if getattr(trace, "customdata", None) is not None:
            trace.textposition = [row[0] for row in trace.customdata]

    max_x = float(plot_df["Effective Volatility (%)"].max())
    min_y = float(plot_df["Projected Annualized Return (%)"].min())
    max_y = float(plot_df["Projected Annualized Return (%)"].max())
    y_span = max(max_y - min_y, 2.0)

    fig.update_layout(
        xaxis_title="Effective Annualized Volatility (%)",
        yaxis_title="Projected Annualized Return / APY (%)",
        xaxis_range=[-6.0, max_x + 12.0],
        yaxis_range=[min_y - 0.18 * y_span, max_y + 0.18 * y_span],
        xaxis_ticksuffix="%",
        yaxis_ticksuffix="%",
        height=520,
        legend_title="Strategy Category",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def _render_tab_3(comp_df: pd.DataFrame, params: dict[str, Any]) -> None:
    """Render Tab 3: Protocol Comparison."""
    st.caption(
        f"Comparing all 8 live markets for **${params['principal']:,.2f}** over **{params['days']} days** "
        f"(Risk-Free Rate: **{params['risk_free_rate'] * 100:.2f}%**; Gas Fee: "
        f"**${params['gas_fee']:,.2f}** on {params['option'].chain}, "
        f"**${0.10 if params['option'].chain == 'Ethereum' else 15.00:,.2f}** default on the alternate chain)."
    )

    st.dataframe(
        comp_df[COMPARISON_DISPLAY_COLUMNS],
        width="stretch",
        hide_index=True,
        column_config={
            "Live Base APY/APR (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Live Reward APR (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Projected Final Value (USD)": st.column_config.NumberColumn(format="$%,.2f"),
            "Net ROI (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Annualized Volatility (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Sharpe Ratio": st.column_config.NumberColumn(format="%.2f"),
            "Protocol TVL ($B)": st.column_config.NumberColumn(format="$%.2fB"),
            "Risk Score (1-10)": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    st.plotly_chart(_build_risk_return_scatter(comp_df), width="stretch")

    best_sharpe = comp_df.loc[comp_df["Sharpe Ratio"].idxmax()]
    best_yield = comp_df.loc[comp_df["Projected Annualized Return (%)"].idxmax()]

    col_s, col_y = st.columns(2)
    with col_s:
        st.success(
            f"**Best Risk-Adjusted Pick (Highest Sharpe):** "
            f"**{best_sharpe['Protocol']} — {best_sharpe['Chain']} — {best_sharpe['Asset']}**\n\n"
            f"Sharpe Ratio **{best_sharpe['Sharpe Ratio']:.2f}** | "
            f"Effective Vol **{best_sharpe['Effective Volatility (%)']:.2f}%** | "
            f"Projected Final Value **${best_sharpe['Projected Final Value (USD)']:,.2f}** "
            f"(Risk Score **{best_sharpe['Risk Score (1-10)']:.1f}/10**)"
        )
    with col_y:
        st.info(
            f"**Highest Raw Yield Pick:** "
            f"**{best_yield['Protocol']} — {best_yield['Chain']} — {best_yield['Asset']}**\n\n"
            f"Projected Annualized Return **{best_yield['Projected Annualized Return (%)']:.2f}%** | "
            f"Projected Final Value **${best_yield['Projected Final Value (USD)']:,.2f}** | "
            f"Sharpe Ratio **{best_yield['Sharpe Ratio']:.2f}** "
            f"(Risk Score **{best_yield['Risk Score (1-10)']:.1f}/10**)"
        )


def _build_simulation_export_csv(
    option: StrategyOption,
    sim: dict[str, Any],
    params: dict[str, Any],
) -> bytes:
    """Serialize current strategy summary header and daily Strategy vs. HODL path to CSV."""
    buffer = io.StringIO()
    summary_rows = pd.DataFrame(
        [
            {"Metric": "Strategy", "Value": option.label},
            {"Metric": "Protocol", "Value": option.protocol},
            {"Metric": "Chain", "Value": option.chain},
            {"Metric": "Asset", "Value": option.asset},
            {"Metric": "Investment Amount (USD)", "Value": f"{params['principal']:.2f}"},
            {"Metric": "Horizon (Days)", "Value": str(params["days"])},
            {"Metric": "Gas Fee (USD)", "Value": f"{params['gas_fee']:.2f}"},
            {"Metric": "Projected Final Value (USD)", "Value": f"{sim['final_value']:.2f}"},
            {"Metric": "HODL Final Value (USD)", "Value": f"{sim['hodl_final_value']:.2f}"},
            {"Metric": "Net Profit (USD)", "Value": f"{sim['net_profit']:.2f}"},
            {"Metric": "Total ROI (%)", "Value": f"{sim['roi_pct'] * 100:.2f}%"},
            {"Metric": sim["effective_rate_label"], "Value": f"{sim['effective_rate'] * 100:.2f}%"},
            {"Metric": "Impermanent Loss", "Value": sim["il_display"]},
        ]
    )
    summary_rows.to_csv(buffer, index=False)
    buffer.write("\n")
    sim["daily_df"].to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def _build_snapshot_table(snapshot: dict[str, Any]) -> pd.DataFrame:
    """Build formatted DataFrame of all live/cached protocol feeds for Tab 4."""
    rows: list[dict[str, Any]] = []
    for rec in snapshot.get("strategies", []):
        endpoint = (
            rec.get("contract_address")
            or rec.get("pool_address")
            or rec.get("source_url")
            or "N/A"
        )
        base_rate_pct = float(rec.get("base_apy", rec.get("apy", 0.0))) * 100.0
        reward_apr_pct = float(rec.get("comp_reward_apr", rec.get("reward_apr", 0.0))) * 100.0
        tvl_usd = float(rec.get("protocol_tvl_usd") or 0.0)

        rows.append(
            {
                "Protocol": rec.get("protocol", ""),
                "Chain": rec.get("chain", ""),
                "Asset": rec.get("asset", ""),
                "Data Source": rec.get("data_source", snapshot.get("data_source", "Cached")),
                "Contract / API Endpoint": endpoint,
                "Live Base APY/APR (%)": round(base_rate_pct, 2),
                "Live Reward APR (%)": round(reward_apr_pct, 2),
                "Protocol TVL (USD)": round(tvl_usd, 2),
                "UTC Timestamp": _format_utc_timestamp(rec.get("fetched_at")),
            }
        )
    return pd.DataFrame(rows)


def _render_tab_4(
    snapshot: dict[str, Any],
    option: StrategyOption,
    sim: dict[str, Any],
    comp_df: pd.DataFrame,
    params: dict[str, Any],
) -> None:
    """Render Tab 4: Live Blockchain Data & Export."""
    st.subheader("Live On-Chain & API Snapshot")
    snapshot_df = _build_snapshot_table(snapshot)

    st.dataframe(
        snapshot_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Live Base APY/APR (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Live Reward APR (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Protocol TVL (USD)": st.column_config.NumberColumn(format="$%,.2f"),
        },
    )

    st.info(
        "**Polygon USDC vs. Bridged USDC.e Note:** "
        "On Polygon PoS, **Uniswap V3** (`0x45dDa9cb7c25131DF268515131f647d726f50608`) concentrates "
        "historical 0.05% WETH pool liquidity in **bridged PoS USDC.e** "
        "(`0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174`), which carries bridge-contract provenance. "
        "In contrast, **Aave V3 Polygon** (`0x794a61358D6845594F94dc1DB02A252b5b4814aD`) uses "
        "**Circle native USDC** (`0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359`), which is issued "
        "natively by Circle on Polygon without third-party bridge wrapping."
    )

    st.subheader("Export Results (CSV)")
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        sim_csv_bytes = _build_simulation_export_csv(option, sim, params)
        st.download_button(
            label="Download Current Strategy Simulation (CSV)",
            data=sim_csv_bytes,
            file_name="simulation_results.csv",
            mime="text/csv",
            width="stretch",
        )
    with col_dl2:
        comp_csv_bytes = comp_df[COMPARISON_DISPLAY_COLUMNS].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download All 8 Protocols Comparison (CSV)",
            data=comp_csv_bytes,
            file_name="protocol_comparison.csv",
            mime="text/csv",
            width="stretch",
        )


def main() -> None:
    """Entry point for the Streamlit DeFi Yield & Risk Simulator dashboard."""
    st.title("DeFi Yield & Risk Simulator")
    st.caption(
        "Interactive on-chain yield, impermanent loss, volatility, and protocol risk analyzer "
        "powered by Ethereum, Polygon, Lido, Aave V3, Compound V3, Uniswap V3, DefiLlama, and CoinGecko."
    )

    force_refresh = bool(st.session_state.pop("force_live_refresh", False))
    snapshot = load_protocol_data(force_refresh=force_refresh)
    prices_df = load_historical_prices(force_refresh=force_refresh)

    _render_status_banner(snapshot)
    params = _render_sidebar()
    option: StrategyOption = params["option"]
    record = _find_strategy_record(snapshot, option)

    sim = _run_strategy_simulation(
        option=option,
        record=record,
        principal=params["principal"],
        days=params["days"],
        price_ratio=params["price_ratio"],
        comp_price_ratio=params["comp_price_ratio"],
        gas_fee=params["gas_fee"],
        concentrated=params["concentrated"],
        range_pct=params["range_pct"],
    )
    comp_df = _build_comparison_dataframe(snapshot, prices_df, params)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. ROI & Yield Simulator",
            "2. Risk & Impermanent Loss Lab",
            "3. Protocol Comparison",
            "4. Live Blockchain Data & Export",
        ]
    )

    with tab1:
        _render_tab_1(option, record, sim, params)

    with tab2:
        _render_tab_2(option, record, sim, prices_df, params)

    with tab3:
        _render_tab_3(comp_df, params)

    with tab4:
        _render_tab_4(snapshot, option, sim, comp_df, params)

    st.divider()
    st.caption(
        "Educational financial simulation tool for academic analysis (VESIM FIN Project 2). "
        "Not financial or investment advice."
    )


if __name__ == "__main__":
    main()
