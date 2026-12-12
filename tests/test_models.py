"""Unit tests verifying mathematical formulas and assumptions in src/models.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import (
    apr_to_apy,
    assign_protocol_risk_score,
    calculate_annualized_volatility,
    calculate_impermanent_loss,
    calculate_sharpe_ratio,
    simulate_liquidity_pool,
    simulate_staking_or_lending,
    simulate_yield_farming,
)


def test_apr_to_apy() -> None:
    """Verify 10% APR compounded daily (n=365) equals ~10.5156% APY."""
    apy = apr_to_apy(0.10, n=365)
    assert apy == pytest.approx(0.105156, abs=0.0002)
    assert apr_to_apy(0.10, n=0) == 0.10


def test_impermanent_loss_doubles() -> None:
    """Verify 2.0x relative price move produces ~ -5.7191% impermanent loss."""
    assert calculate_impermanent_loss(2.0) == pytest.approx(-0.057191, abs=0.0001)


def test_impermanent_loss_halves() -> None:
    """Verify 0.5x relative price move also produces ~ -5.7191% impermanent loss."""
    assert calculate_impermanent_loss(0.5) == pytest.approx(-0.057191, abs=0.0001)


def test_impermanent_loss_no_change() -> None:
    """Verify unchanged relative price (1.0x) produces exactly 0.0% impermanent loss."""
    assert calculate_impermanent_loss(1.0) == 0.0


def test_staking_and_gas_erosion() -> None:
    """Verify $1,000 at 4% APY over 365 days with $15 gas yields $1,025 and 2.5% ROI."""
    result = simulate_staking_or_lending(
        principal=1000.0,
        apy=0.04,
        days=365,
        price_ratio=1.0,
        gas_fee=15.0,
    )
    assert result["final_value"] == pytest.approx(1025.0, abs=1e-9)
    assert result["roi_pct"] == pytest.approx(0.025, abs=1e-9)
    assert result["net_profit"] == pytest.approx(25.0, abs=1e-9)


def test_yield_farming_reward_sensitivity() -> None:
    """Verify reward-token price drop from 1.0x to 0.5x reduces Compound V3 farming profit."""
    base_case = simulate_yield_farming(
        principal=10000.0,
        base_apy=0.02,
        reward_apr=0.04,
        days=365,
        base_price_ratio=1.0,
        reward_price_ratio=1.0,
        gas_fee=10.0,
    )
    halved_reward_case = simulate_yield_farming(
        principal=10000.0,
        base_apy=0.02,
        reward_apr=0.04,
        days=365,
        base_price_ratio=1.0,
        reward_price_ratio=0.5,
        gas_fee=10.0,
    )
    assert base_case["reward_yield_usd"] == pytest.approx(400.0, abs=1e-9)
    assert halved_reward_case["reward_yield_usd"] == pytest.approx(200.0, abs=1e-9)
    assert halved_reward_case["net_profit"] == pytest.approx(
        base_case["net_profit"] - 200.0, abs=1e-9
    )


def test_lp_fees_vs_il() -> None:
    """Verify LP underperforms HODL by ~5.72% at 0% fees and beats HODL with high fees."""
    lp_zero_fees = simulate_liquidity_pool(
        principal=1000.0,
        fee_apr=0.0,
        days=365,
        price_ratio=2.0,
        gas_fee=0.0,
        concentrated=False,
    )
    relative_diff = (
        lp_zero_fees["final_value"] - lp_zero_fees["hodl_final_value"]
    ) / lp_zero_fees["hodl_final_value"]
    assert relative_diff == pytest.approx(-0.057191, abs=0.0001)
    assert lp_zero_fees["net_vs_hodl"] < 0

    lp_high_fees = simulate_liquidity_pool(
        principal=1000.0,
        fee_apr=0.15,
        days=365,
        price_ratio=2.0,
        gas_fee=0.0,
        concentrated=False,
    )
    assert lp_high_fees["net_vs_hodl"] > 0
    assert lp_high_fees["final_value"] > lp_high_fees["hodl_final_value"]


def test_volatility_constant_series() -> None:
    """Verify flat stablecoin prices give 0.0 volatility and trigger the 1.5% Sharpe floor."""
    flat_prices = pd.Series([1.0] * 30)
    vol = calculate_annualized_volatility(flat_prices)
    assert vol == 0.0

    sharpe_info = calculate_sharpe_ratio(
        annual_return=0.05,
        annual_volatility=vol,
        risk_free_rate=0.04,
        min_vol_floor=0.015,
    )
    assert sharpe_info["raw_volatility"] == 0.0
    assert sharpe_info["floor_applied"] is True
    assert sharpe_info["effective_volatility"] == pytest.approx(0.015, abs=1e-12)
    assert sharpe_info["sharpe_ratio"] == pytest.approx((0.05 - 0.04) / 0.015, rel=1e-9)


def test_protocol_risk_score_ordering() -> None:
    """Verify Uniswap V3 Polygon LP scores higher risk than Aave V3 Ethereum USDC Lending."""
    aave_eth = assign_protocol_risk_score(
        protocol="Aave V3",
        strategy="Lending",
        chain="Ethereum",
        tvl_usd=13_758_597_292.0,
    )
    uni_poly = assign_protocol_risk_score(
        protocol="Uniswap V3",
        strategy="Liquidity Pool (LP)",
        chain="Polygon",
        tvl_usd=2_603_278_573.0,
    )
    assert uni_poly["score"] > aave_eth["score"]
