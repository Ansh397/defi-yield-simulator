"""Quantitative financial, impermanent loss, volatility, and risk models for DeFi yield simulation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365


def _compute_return_metrics(final_value: float, principal: float, days: int) -> tuple[float, float, float]:
    """Compute net profit, ROI percentage (decimal), and annualized return."""
    net_profit = final_value - principal
    roi_pct = (net_profit / principal) if principal > 0 else 0.0
    if days > 0 and final_value > 0 and principal > 0:
        annualized_return = ((final_value / principal) ** (DAYS_PER_YEAR / days)) - 1.0
    else:
        annualized_return = 0.0
    return float(net_profit), float(roi_pct), float(annualized_return)


def apr_to_apy(apr: float, n: int = DAYS_PER_YEAR) -> float:
    """[STANDARD FORMULA] Convert nominal APR to APY with n compounding periods per year."""
    if n <= 0:
        return float(apr)
    return float((1.0 + apr / n) ** n - 1.0)


def simulate_staking_or_lending(
    principal: float,
    apy: float,
    days: int,
    price_ratio: float = 1.0,
    gas_fee: float = 0.0,
) -> dict[str, Any]:
    """[STANDARD FORMULA] Simulate daily compounded staking or lending against passive HODL."""
    if days < 0:
        raise ValueError("days must be non-negative")

    rows: list[dict[str, float | int]] = []
    for t in range(days + 1):
        token_multiplier = (1.0 + apy) ** (t / DAYS_PER_YEAR)
        p_t = 1.0 + (price_ratio - 1.0) * (t / days) if days > 0 else price_ratio
        fee_t = gas_fee if t > 0 else 0.0
        strategy_value_t = principal * p_t * token_multiplier - fee_t
        hodl_value_t = principal * p_t
        rows.append(
            {
                "day": t,
                "strategy_value": float(strategy_value_t),
                "hodl_value": float(hodl_value_t),
            }
        )

    daily_df = pd.DataFrame(rows)
    final_value = float(daily_df["strategy_value"].iloc[-1])
    hodl_final_value = float(daily_df["hodl_value"].iloc[-1])
    yield_only_profit = float(
        principal * price_ratio * (((1.0 + apy) ** (days / DAYS_PER_YEAR)) - 1.0)
    )
    net_profit, roi_pct, annualized_return = _compute_return_metrics(final_value, principal, days)

    return {
        "final_value": final_value,
        "hodl_final_value": hodl_final_value,
        "yield_only_profit": yield_only_profit,
        "net_profit": net_profit,
        "roi_pct": roi_pct,
        "annualized_return": annualized_return,
        "daily_df": daily_df,
    }


def simulate_yield_farming(
    principal: float,
    base_apy: float,
    reward_apr: float,
    days: int,
    base_price_ratio: float = 1.0,
    reward_price_ratio: float = 1.0,
    gas_fee: float = 0.0,
) -> dict[str, Any]:
    """[STANDARD FORMULA + UNCOMPOUNDED REWARD CLAIM ASSUMPTION] Simulate lending plus linear reward tokens."""
    if days < 0:
        raise ValueError("days must be non-negative")

    rows: list[dict[str, float | int]] = []
    for t in range(days + 1):
        p_base_t = 1.0 + (base_price_ratio - 1.0) * (t / days) if days > 0 else base_price_ratio
        p_rew_t = 1.0 + (reward_price_ratio - 1.0) * (t / days) if days > 0 else reward_price_ratio
        base_t = principal * p_base_t * ((1.0 + base_apy) ** (t / DAYS_PER_YEAR))
        reward_t = principal * reward_apr * (t / DAYS_PER_YEAR) * p_rew_t
        fee_t = gas_fee if t > 0 else 0.0
        rows.append(
            {
                "day": t,
                "strategy_value": float(base_t + reward_t - fee_t),
                "hodl_value": float(principal * p_base_t),
            }
        )

    daily_df = pd.DataFrame(rows)
    base_final = principal * base_price_ratio * ((1.0 + base_apy) ** (days / DAYS_PER_YEAR))
    reward_value = principal * reward_apr * (days / DAYS_PER_YEAR) * reward_price_ratio
    final_value = float(base_final + reward_value - gas_fee)
    hodl_final_value = float(principal * base_price_ratio)
    base_yield_usd = float(base_final - hodl_final_value)
    reward_yield_usd = float(reward_value)
    net_profit, roi_pct, annualized_return = _compute_return_metrics(final_value, principal, days)

    return {
        "final_value": final_value,
        "base_yield_usd": base_yield_usd,
        "reward_yield_usd": reward_yield_usd,
        "hodl_final_value": hodl_final_value,
        "net_profit": net_profit,
        "roi_pct": roi_pct,
        "annualized_return": annualized_return,
        "daily_df": daily_df,
    }


def calculate_impermanent_loss(price_ratio: float) -> float:
    """[STANDARD 50/50 AMM FORMULA] Return impermanent loss as a negative decimal for price_ratio > 0."""
    if price_ratio <= 0:
        raise ValueError("price_ratio must be strictly greater than 0")
    return float((2.0 * np.sqrt(price_ratio)) / (1.0 + price_ratio) - 1.0)


def calculate_concentrated_il_approx(
    price_ratio: float,
    range_pct: float = 0.50,
) -> dict[str, Any]:
    """[PROJECT MODELING ASSUMPTION — EDUCATIONAL APPROXIMATION] Approximate Uniswap V3 concentrated IL."""
    if price_ratio <= 0:
        raise ValueError("price_ratio must be strictly greater than 0")
    if range_pct <= 0:
        raise ValueError("range_pct must be strictly greater than 0")

    p_min = max(0.05, 1.0 - range_pct)
    p_max = 1.0 + range_pct
    multiplier = float(1.0 / (1.0 - np.sqrt(p_min / p_max)))
    il_v2 = calculate_impermanent_loss(price_ratio)
    il_v3 = float(max(-0.99, il_v2 * multiplier))

    if p_min <= price_ratio <= p_max:
        in_range = True
        note = (
            f"In range [{p_min:.2f}x, {p_max:.2f}x]: active capital efficiency "
            f"multiplier is {multiplier:.2f}x."
        )
    else:
        in_range = False
        note = (
            f"Out of range [{p_min:.2f}x, {p_max:.2f}x]: position converted 100% to the "
            "underperforming asset and fee accrual stops outside range."
        )

    return {
        "il_v2": il_v2,
        "il_v3": il_v3,
        "multiplier": multiplier,
        "in_range": in_range,
        "note": note,
    }


def simulate_liquidity_pool(
    principal: float,
    fee_apr: float,
    days: int,
    price_ratio: float = 1.0,
    gas_fee: float = 0.0,
    concentrated: bool = False,
    range_pct: float = 0.50,
) -> dict[str, Any]:
    """[STANDARD LP FORMULA + OPTIONAL V3 ASSUMPTION] Simulate 50/50 AMM LP performance vs HODL."""
    if days < 0:
        raise ValueError("days must be non-negative")
    if price_ratio <= 0:
        raise ValueError("price_ratio must be strictly greater than 0")

    hodl_value = float(principal * (1.0 + price_ratio) / 2.0)

    if not concentrated:
        il_pct = calculate_impermanent_loss(price_ratio)
        fees_earned = float(principal * fee_apr * (days / DAYS_PER_YEAR))
        in_range = True
        multiplier = 1.0
        note = "Full-range 50/50 AMM liquidity position."
    else:
        v3 = calculate_concentrated_il_approx(price_ratio, range_pct)
        il_pct = float(v3["il_v3"])
        multiplier = float(v3["multiplier"])
        in_range = bool(v3["in_range"])
        fees_earned = float(
            principal * fee_apr * (multiplier if in_range else 0.5) * (days / DAYS_PER_YEAR)
        )
        note = str(v3["note"])

    lp_value_no_fees = float(hodl_value * (1.0 + il_pct))
    final_value = float(lp_value_no_fees + fees_earned - gas_fee)
    il_usd = float(lp_value_no_fees - hodl_value)
    net_vs_hodl = float(final_value - hodl_value)
    net_profit, roi_pct, annualized_return = _compute_return_metrics(final_value, principal, days)

    rows: list[dict[str, float | int]] = []
    for t in range(days + 1):
        p_t = 1.0 + (price_ratio - 1.0) * (t / days) if days > 0 else price_ratio
        hodl_t = principal * (1.0 + p_t) / 2.0
        if not concentrated:
            il_t = calculate_impermanent_loss(p_t)
        else:
            il_t = calculate_concentrated_il_approx(p_t, range_pct)["il_v3"]
        fees_t = fees_earned * (t / days) if days > 0 else 0.0
        fee_t = gas_fee if t > 0 else 0.0
        strategy_t = hodl_t * (1.0 + il_t) + fees_t - fee_t
        rows.append(
            {
                "day": t,
                "strategy_value": float(strategy_t),
                "hodl_value": float(hodl_t),
            }
        )

    return {
        "final_value": final_value,
        "hodl_final_value": hodl_value,
        "lp_value_no_fees": lp_value_no_fees,
        "fees_earned": fees_earned,
        "il_pct": il_pct,
        "il_usd": il_usd,
        "net_vs_hodl": net_vs_hodl,
        "net_profit": net_profit,
        "roi_pct": roi_pct,
        "annualized_return": annualized_return,
        "concentrated": concentrated,
        "multiplier": multiplier,
        "in_range": in_range,
        "note": note,
        "daily_df": pd.DataFrame(rows),
    }


def calculate_annualized_volatility(price_series: pd.Series) -> float:
    """[STANDARD QUANT FORMULA — 365-DAY CRYPTO CALENDAR] Annualized log-return volatility."""
    if price_series is None or len(price_series) < 2:
        return 0.0
    clean = pd.to_numeric(price_series, errors="coerce").dropna()
    clean = clean[clean > 0]
    if len(clean) < 2:
        return 0.0
    log_ret = np.log(clean / clean.shift(1)).dropna()
    if len(log_ret) < 2:
        return 0.0
    std = log_ret.std(ddof=1)
    if pd.isna(std):
        return 0.0
    return float(std * np.sqrt(DAYS_PER_YEAR))


def calculate_lp_portfolio_volatility(
    series_a: pd.Series,
    series_b: pd.Series,
    w_a: float = 0.5,
    w_b: float = 0.5,
) -> float:
    """[STANDARD QUANT FORMULA — 365-DAY CRYPTO CALENDAR] Two-asset LP portfolio volatility."""
    vol_a = calculate_annualized_volatility(series_a)
    vol_b = calculate_annualized_volatility(series_b)

    clean_a = pd.to_numeric(series_a, errors="coerce").where(lambda s: s > 0)
    clean_b = pd.to_numeric(series_b, errors="coerce").where(lambda s: s > 0)
    log_a = np.log(clean_a / clean_a.shift(1))
    log_b = np.log(clean_b / clean_b.shift(1))
    aligned = pd.concat([log_a, log_b], axis=1).dropna()

    if len(aligned) >= 2 and vol_a > 0 and vol_b > 0:
        corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
        corr_val = 0.0 if pd.isna(corr) else float(corr)
    else:
        corr_val = 0.0

    variance = (
        (w_a**2) * (vol_a**2)
        + (w_b**2) * (vol_b**2)
        + 2.0 * w_a * w_b * corr_val * vol_a * vol_b
    )
    return float(np.sqrt(max(0.0, variance)))


def calculate_sharpe_ratio(
    annual_return: float,
    annual_volatility: float,
    risk_free_rate: float = 0.04,
    min_vol_floor: float = 0.015,
) -> dict[str, Any]:
    """[STANDARD SHARPE FORMULA + 1.5% STABLECOIN VOLATILITY FLOOR ASSUMPTION] Compute Sharpe ratio."""
    raw_vol = float(annual_volatility)
    effective_vol = max(raw_vol, float(min_vol_floor))
    floor_applied = raw_vol < float(min_vol_floor)
    sharpe = (float(annual_return) - float(risk_free_rate)) / effective_vol if effective_vol > 0 else 0.0

    return {
        "sharpe_ratio": float(sharpe),
        "raw_volatility": raw_vol,
        "effective_volatility": float(effective_vol),
        "floor_applied": floor_applied,
        "risk_free_rate": float(risk_free_rate),
    }


def assign_protocol_risk_score(
    protocol: str,
    strategy: str,
    chain: str,
    tvl_usd: float,
) -> dict[str, Any]:
    """[PROJECT MODELING ASSUMPTION — TRANSPARENT HEURISTIC RUBRIC] Score protocol risk from 1 to 10."""
    base_score = 2.0
    breakdown: list[str] = [f"Base protocol score: {base_score:.1f}"]

    if tvl_usd >= 10_000_000_000:
        tvl_adj = 0.0
        tvl_desc = "TVL >= $10B (+0.0: deep liquidity and battle-tested scale)"
    elif tvl_usd >= 2_000_000_000:
        tvl_adj = 0.8
        tvl_desc = "TVL $2B-$10B (+0.8: established liquidity)"
    else:
        tvl_adj = 1.8
        tvl_desc = "TVL < $2B (+1.8: smaller TVL depth)"
    breakdown.append(tvl_desc)

    strat_lower = strategy.lower()
    if "liquidity" in strat_lower or "lp" in strat_lower:
        strat_adj = 3.0
        strat_desc = "Liquidity Pool / IL exposure (+3.0)"
    elif "farming" in strat_lower:
        strat_adj = 1.5
        strat_desc = "Yield Farming with reward token emission risk (+1.5)"
    elif "staking" in strat_lower:
        strat_adj = 1.2
        strat_desc = "Liquid Staking validator & depeg risk (+1.2)"
    else:
        strat_adj = 0.5
        strat_desc = "Lending smart contract & utilization risk (+0.5)"
    breakdown.append(strat_desc)

    chain_lower = chain.lower()
    if "polygon" in chain_lower:
        chain_adj = 0.8
        chain_desc = "Polygon chain (+0.8: bridge/sidechain & USDC.e risk)"
    else:
        chain_adj = 0.0
        chain_desc = "Ethereum Mainnet (+0.0: highest settlement security)"
    breakdown.append(chain_desc)

    raw_score = base_score + tvl_adj + strat_adj + chain_adj
    score = float(min(10.0, max(1.0, raw_score)))

    if score <= 3.5:
        label = "Low Risk"
    elif score <= 6.5:
        label = "Moderate Risk"
    else:
        label = "High Risk"

    return {
        "protocol": protocol,
        "strategy": strategy,
        "chain": chain,
        "tvl_usd": float(tvl_usd),
        "score": round(score, 2),
        "label": label,
        "breakdown": breakdown,
    }
