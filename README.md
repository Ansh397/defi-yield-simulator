# DeFi Yield & Risk Simulator

**VESIM FIN Project 2** — An interactive DeFi yield, impermanent loss, historical volatility, and protocol risk simulator built with Python, Web3.py, pandas, NumPy, Plotly, and Streamlit.

Live Demo: **[https://vesim-defi-yield-simulator.streamlit.app](https://vesim-defi-yield-simulator.streamlit.app)**

---

## Project Overview

This application pulls live on-chain smart contract rates and public DeFi API metrics across **Ethereum Mainnet** and **Polygon PoS**, pairs them with **180-day historical token prices**, and evaluates **8 real DeFi strategies** side by side against a passive **HODL** benchmark and a **US T-Bill risk-free rate**.

Key capabilities:
- **Tab 1 — ROI & Yield Simulator:** Projects daily portfolio growth vs. passive HODL net of chain-specific gas fees, splitting base lending interest from reward-token emissions (Compound V3) and fee revenue from impermanent loss (Uniswap V3).
- **Tab 2 — Risk & Impermanent Loss Lab:** Computes 180-day annualized volatility (365-day crypto calendar), Sharpe ratio (with a 1.5% stablecoin floor), 1–10 protocol risk score breakdown, interactive `-80%` to `+300%` Impermanent Loss curve (with optional Uniswap V3 concentrated approximation), and 30-day rolling volatility charts.
- **Tab 3 — Protocol Comparison:** Benchmarks all 8 strategies simultaneously in a sortable comparison table, interactive Risk-vs-Return TVL bubble plot, and automatic **Best Risk-Adjusted (Highest Sharpe)** vs. **Highest Raw Yield** callouts.
- **Tab 4 — Live Blockchain Data & Export:** Displays live contract/API provenance, clarifies Polygon `USDC` vs. bridged `USDC.e` token differences, and provides one-click CSV exports (`simulation_results.csv` and `protocol_comparison.csv`).

---

## Architecture Overview

```text
+-----------------------------------------------------------------------+
| 1. Data Layer (src/fetchers/* + src/data_fetcher.py)                  |
|    - On-chain RPC reads (Web3.py -> Alchemy Ethereum & Polygon)       |
|    - Public APIs (Lido, GeckoTerminal, DefiLlama, CoinGecko Demo)     |
|    - Automatic JSON/CSV cache fallback (data/protocol_snapshot.json,  |
|      data/historical_prices.csv)                                      |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
| 2. Modeling Engine (src/models.py + tests/test_models.py)             |
|    - APR -> APY compounding, RAY & per-second rate conversions        |
|    - Staking/Lending, Yield Farming, and 50/50 + V3 LP simulations    |
|    - 365-day log-return volatility, Sharpe ratio, 1-10 Risk Rubric    |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
| 3. Interactive Dashboard (app.py)                                     |
|    - Streamlit sidebar controls + @st.cache_data(ttl=600)             |
|    - 4 interactive tabs with Plotly charts & CSV download buttons     |
+-----------------------------------------------------------------------+
```

Optional educational reference contract: [`contracts/YieldVaultSimulator.sol`](contracts/YieldVaultSimulator.sol) (Solidity `^0.8.20`, demonstrating `1e18`-scaled per-second yield accrual math for teaching purposes only).

---

## Verified Protocols, Networks & Data Sources

| Protocol | Network | Strategy / Asset | Data Source / Verified Contract Address |
| :--- | :--- | :--- | :--- |
| **Lido** | Ethereum | Liquid Staking — `ETH (stETH)` | Lido Public API (`eth-api.lido.fi/v1/protocol/steth/apr/sma` & `/last`) |
| **Aave V3** | Ethereum | Lending — `USDC` & `WETH` | On-chain Pool `0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2` (`getReserveData`) |
| **Aave V3** | Polygon PoS | Lending — `USDC (Native)` & `WETH` | On-chain Pool `0x794a61358D6845594F94dc1DB02A252b5b4814aD` (`getReserveData`) |
| **Compound V3** | Ethereum | Yield Farming — `USDC` + live `COMP` rewards | On-chain Comet `0xc3d688B66703497DAA19211EEdff47f25384cdc3` + CoinGecko `COMP`/`USDC` spot price |
| **Uniswap V3** | Ethereum | LP (0.05%) — `WETH / USDC (0.05%)` | GeckoTerminal v2 pool `0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640` |
| **Uniswap V3** | Polygon PoS | LP (0.05%) — `WETH / USDC.e (0.05%)` | GeckoTerminal v2 pool `0x45dDa9cb7c25131DF268515131f647d726f50608` (uses bridged PoS `USDC.e` `0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174`, unlike Aave V3 Polygon which uses native `USDC` `0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359`) |
| **DefiLlama** | Cross-Chain | Protocol-Wide TVL (USD) | DefiLlama API (`api.llama.fi/tvl/{slug}` for `lido`, `aave`, `compound-finance`, `uniswap`) |
| **CoinGecko** | Market Data | 180-day daily price history & `COMP`/`USDC` prices | CoinGecko Demo API (`ETH`, `USDC`, `POL`, `AAVE`, `COMP`, `UNI`) |

---

## Standard Formulas vs. Project Modeling Assumptions

Every function in [`src/models.py`](src/models.py) is explicitly tagged in its docstring as `[STANDARD FORMULA]` or `[PROJECT MODELING ASSUMPTION]`:

| Component | Category | Formula / Rule Used |
| :--- | :--- | :--- |
| **APR to APY Compounding** | Standard Formula | `(1 + APR / n)^n - 1` (`n = 365` for Lido; `n = 31,536,000` seconds/yr for Aave V3 & Compound V3) |
| **Aave V3 Rate Conversion** | Standard Formula | `supply_apr = currentLiquidityRate / 1e27` (27-decimal RAY format) |
| **Compound V3 Base & COMP APR** | Standard Formula | `base_apr = (getSupplyRate * 31,536,000) / 1e18`; `comp_apr = (speed / scale * 31,536,000 * COMP_USD) / total_supply_usd` |
| **Uniswap V3 Fee APR** | Standard Formula | `(volume_24h_usd * 0.0005 * 365) / pool_tvl_usd` (uncompounded primary LP metric) |
| **50/50 AMM Impermanent Loss** | Standard Formula | `(2 * sqrt(price_ratio)) / (1 + price_ratio) - 1` (`-5.72%` at `2.0x`) |
| **365-Day Volatility & Sharpe** | Standard Formula | `std(ln(P_t / P_{t-1})) * sqrt(365)`; `Sharpe = (annual_return - risk_free_rate) / effective_vol` |
| **1.5% Stablecoin Vol Floor** | Modeling Assumption | `effective_vol = max(raw_vol, 0.015)` prevents near-zero division on USDC strategies |
| **4.0% Risk-Free Benchmark** | Modeling Assumption | Default US T-Bill benchmark rate (user-adjustable `0.0%`–`10.0%`) |
| **Uncompounded Reward Claim** | Modeling Assumption | Compound V3 `total_apy = base_apy + comp_reward_apr` (rewards valued linearly without auto-compounding) |
| **Concentrated V3 Approx.** | Modeling Assumption | Educational symmetric band multiplier `1 / (1 - sqrt(P_min / P_max))`; fee accrual drops out of range |
| **1–10 Protocol Risk Score** | Modeling Assumption | Base `2.0` + TVL depth (`+0.0` / `+0.8` / `+1.8`) + Strategy (`+0.5` to `+3.0`) + Chain (`+0.0` Eth / `+0.8` Polygon) |

---

## Local Setup

1. **Prerequisites:** Python **3.12+** (tested on Python 3.12+ / 3.14.6) and free API credentials for Alchemy (Ethereum + Polygon) and CoinGecko Demo.

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Upgrade pip and install dependencies:**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Configure local secrets (never commit `.env`):**
   Copy `.env.example` to `.env` and fill in your credentials:
   ```env
   ALCHEMY_ETH_URL=
   ALCHEMY_POLYGON_URL=
   COINGECKO_DEMO_API_KEY=
   ```

5. **Populate local cache / verify connections (optional):**
   ```bash
   python src/check_connections.py
   python src/data_fetcher.py
   ```

6. **Run the unit test suite:**
   ```bash
   pytest -v
   ```

7. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## Streamlit Community Cloud Deployment

`src/data_fetcher.py` uses `get_secret(key_name)`, which reads `os.getenv()` first and automatically falls back to `st.secrets` when deployed on Streamlit Community Cloud.

1. Push the repository to GitHub (`.gitignore` excludes `.env`, `.streamlit/secrets.toml`, and `.venv/`).
2. In Streamlit Community Cloud, create a new app pointing to `app.py`.
3. Open **App Settings -> Secrets** and paste the following TOML template with your real credentials:
   ```toml
   ALCHEMY_ETH_URL = ""
   ALCHEMY_POLYGON_URL = ""
   COINGECKO_DEMO_API_KEY = ""
   ```
4. Deploy the app and copy the generated public URL into the **Live Demo** placeholder at the top of this README.

---

*Disclaimer: Educational financial simulation tool for academic analysis (VESIM FIN Project 2). Not financial or investment advice.*
