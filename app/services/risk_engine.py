"""
Risk engine — orchestrates all calculations for a portfolio.

Computes:
  - All six VaR figures (3 methods x 2 confidence levels)
  - Sharpe ratio
  - Beta vs benchmark (SPY)
  - Annualized return and volatility
  - Max drawdown
  - Kelly criterion position sizing per holding
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

from app.config import get_settings
from app.schemas.risk import PositionSizing, RiskMetrics, VaRResult
from app.services.var_calculator import VaRCalculator

logger = logging.getLogger(__name__)
settings = get_settings()

TRADING_DAYS = 252


class RiskEngine:
    def __init__(self, market_data_service):
        self.market_data = market_data_service

    async def compute(
        self,
        portfolio,           # Portfolio ORM object
        lookback_days: int = 252,
    ) -> RiskMetrics:
        tickers = [h.ticker for h in portfolio.holdings]
        if not tickers:
            raise ValueError("Portfolio has no holdings")

        # ── Fetch market data ─────────────────────────────────────────────────
        benchmark = [settings.benchmark_ticker]
        all_tickers = list(set(tickers + benchmark))

        prices = await self.market_data.get_prices(all_tickers, lookback_days)
        returns_df = await self.market_data.get_returns(tickers, lookback_days)

        # ── Weights ───────────────────────────────────────────────────────────
        weights_map = VaRCalculator.compute_weights(portfolio.holdings, prices)
        # Align weights with returns_df columns
        aligned_tickers = [t for t in returns_df.columns if t in weights_map]
        weights = np.array([weights_map[t] for t in aligned_tickers])
        returns_df = returns_df[aligned_tickers]

        # Normalize weights (handles floating point drift)
        weights = weights / weights.sum()

        # ── Portfolio return series ───────────────────────────────────────────
        portfolio_returns = VaRCalculator.build_portfolio_returns(returns_df, weights)

        # ── VaR ───────────────────────────────────────────────────────────────
        total_value = sum(
            float(h.quantity) * float(prices[h.ticker].iloc[-1])
            for h in portfolio.holdings
            if h.ticker in prices
        )

        def _var_result(method: str, confidence: float, var_pct: float) -> VaRResult:
            dollar = var_pct * total_value
            pct_str = f"{var_pct * 100:.2f}%"
            conf_str = f"{int(confidence * 100)}%"
            return VaRResult(
                confidence=confidence,
                method=method,
                var_pct=round(var_pct, 6),
                var_dollar=round(dollar, 2),
                interpretation=(
                    f"With {conf_str} confidence, the portfolio will not lose more than "
                    f"{pct_str} (${dollar:,.2f}) in a single trading day."
                ),
            )

        n_sims = settings.monte_carlo_simulations

        var_hist_95 = VaRCalculator.historical(portfolio_returns, 0.95)
        var_hist_99 = VaRCalculator.historical(portfolio_returns, 0.99)
        var_param_95 = VaRCalculator.parametric(portfolio_returns, 0.95)
        var_param_99 = VaRCalculator.parametric(portfolio_returns, 0.99)
        var_mc_95 = VaRCalculator.monte_carlo(returns_df, weights, 0.95, n_sims)
        var_mc_99 = VaRCalculator.monte_carlo(returns_df, weights, 0.99, n_sims)

        # ── Annualized stats ──────────────────────────────────────────────────
        ann_return = float(portfolio_returns.mean() * TRADING_DAYS)
        ann_vol = float(portfolio_returns.std() * np.sqrt(TRADING_DAYS))

        # ── Sharpe ratio ──────────────────────────────────────────────────────
        # Sharpe = (R_p - R_f) / σ_p  (annualized)
        # We use log returns, so Rf needs to be converted to daily log scale
        daily_rf = settings.risk_free_rate / TRADING_DAYS
        excess_returns = portfolio_returns - daily_rf
        sharpe = float((excess_returns.mean() / portfolio_returns.std()) * np.sqrt(TRADING_DAYS))

        # ── Beta ──────────────────────────────────────────────────────────────
        beta = self._compute_beta(portfolio_returns, prices, lookback_days)

        # ── Max drawdown ──────────────────────────────────────────────────────
        max_dd = self._compute_max_drawdown(portfolio_returns)

        # ── Position sizing (Kelly) ───────────────────────────────────────────
        position_sizing = self._compute_position_sizing(
            returns_df, weights, aligned_tickers, weights_map
        )

        return RiskMetrics(
            portfolio_id=portfolio.id,
            calculated_at=datetime.now(timezone.utc),
            total_value=round(total_value, 2),
            var_historical_95=_var_result("historical", 0.95, var_hist_95),
            var_historical_99=_var_result("historical", 0.99, var_hist_99),
            var_parametric_95=_var_result("parametric", 0.95, var_param_95),
            var_parametric_99=_var_result("parametric", 0.99, var_param_99),
            var_montecarlo_95=_var_result("montecarlo", 0.95, var_mc_95),
            var_montecarlo_99=_var_result("montecarlo", 0.99, var_mc_99),
            annualized_return=round(ann_return, 6),
            annualized_volatility=round(ann_vol, 6),
            sharpe_ratio=round(sharpe, 4),
            beta=round(beta, 4),
            max_drawdown=round(max_dd, 6),
            position_sizing=position_sizing,
            lookback_days=lookback_days,
            tickers_used=aligned_tickers,
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _compute_beta(
        self,
        portfolio_returns: pd.Series,
        prices: dict[str, pd.Series],
        lookback_days: int,
    ) -> float:
        """
        Beta = Cov(R_p, R_m) / Var(R_m)

        Measures systematic risk relative to the market (SPY).
        Beta > 1 means portfolio amplifies market moves.
        Beta < 1 means portfolio is less sensitive to market swings.
        """
        benchmark = settings.benchmark_ticker
        if benchmark not in prices or prices[benchmark].empty:
            logger.warning("Benchmark %s not available, returning beta=1.0", benchmark)
            return 1.0

        bm_prices = prices[benchmark]
        import numpy as np
        bm_returns = np.log(bm_prices / bm_prices.shift(1)).dropna()

        # Align to common dates
        common = portfolio_returns.index.intersection(bm_returns.index)
        if len(common) < 30:
            return 1.0

        p = portfolio_returns.loc[common].values
        m = bm_returns.loc[common].values
        cov_matrix = np.cov(p, m)
        return float(cov_matrix[0, 1] / cov_matrix[1, 1])

    def _compute_max_drawdown(self, returns: pd.Series) -> float:
        """
        Maximum peak-to-trough decline in cumulative returns.

        Expressed as a positive fraction (e.g. 0.15 = 15% drawdown).
        Uses log returns, so cumulative return = exp(sum of log returns).
        """
        cumulative = np.exp(returns.cumsum())
        rolling_max = cumulative.cummax()
        drawdowns = (cumulative - rolling_max) / rolling_max
        return float(-drawdowns.min())

    def _compute_position_sizing(
        self,
        returns_df: pd.DataFrame,
        weights: np.ndarray,
        tickers: list[str],
        weights_map: dict[str, float],
    ) -> list[PositionSizing]:
        """
        Kelly Criterion for each holding.

        Full Kelly: f* = μ / σ²   (for each asset independently)
        Half Kelly:  f* / 2        (recommended — reduces risk of ruin
                                    due to estimation error in μ and σ)

        Kelly fractions can exceed 1 (or be negative for losing assets),
        so we clamp and explain in the recommendation.
        """
        sizing: list[PositionSizing] = []

        for i, ticker in enumerate(tickers):
            r = returns_df[ticker]
            mu_daily = float(r.mean())
            sigma_daily = float(r.std())

            mu_annual = mu_daily * TRADING_DAYS
            sigma_annual = sigma_daily * np.sqrt(TRADING_DAYS)

            # Kelly fraction (annual scale)
            if sigma_annual == 0:
                kelly = 0.0
            else:
                kelly = (mu_annual - settings.risk_free_rate) / (sigma_annual ** 2)

            half_kelly = kelly / 2
            current_weight = weights_map.get(ticker, 0.0)

            if kelly <= 0:
                rec = f"Negative Kelly ({kelly:.2f}) suggests {ticker} has insufficient risk-adjusted return — consider reducing or exiting."
            elif half_kelly < current_weight - 0.05:
                rec = f"Current weight ({current_weight:.1%}) exceeds half-Kelly ({half_kelly:.1%}) — consider trimming."
            elif half_kelly > current_weight + 0.05:
                rec = f"Current weight ({current_weight:.1%}) is below half-Kelly ({half_kelly:.1%}) — room to add."
            else:
                rec = f"Position sizing looks appropriate for {ticker}."

            sizing.append(PositionSizing(
                ticker=ticker,
                current_weight=round(current_weight, 4),
                kelly_fraction=round(min(kelly, 5.0), 4),   # cap display at 5x
                half_kelly=round(min(half_kelly, 2.5), 4),
                expected_annual_return=round(mu_annual, 4),
                annual_volatility=round(sigma_annual, 4),
                recommendation=rec,
            ))

        return sizing
