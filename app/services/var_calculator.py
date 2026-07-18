"""
Value at Risk (VaR) calculator — three methods.

VaR answers: "What is the maximum I expect to lose, with X% confidence,
over the next trading day?"

All three methods are implemented:

  1. Historical Simulation
     Rank actual past portfolio returns and take the tail percentile.
     No distributional assumptions — captures fat tails and skew.
     Weakness: assumes history repeats; misses tail events not in sample.

  2. Parametric (Variance-Covariance)
     Assumes portfolio returns are normally distributed.
     VaR = μ - z_α * σ  (where z_α is the z-score for confidence α)
     Fast and transparent; underestimates risk when returns are fat-tailed.

  3. Monte Carlo Simulation
     Draw N random scenarios from a multivariate normal distribution
     calibrated to the historical covariance matrix.
     Captures correlation structure; computationally heavier.
     Better than parametric for multi-asset portfolios.

All methods return VaR as a LOSS (positive number = money at risk).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class VaRCalculator:
    """
    Stateless VaR engine. All methods take a portfolio_returns Series
    (weighted daily returns of the full portfolio) and confidence level.
    """

    # ── Historical Simulation ──────────────────────────────────────────────────

    @staticmethod
    def historical(
        portfolio_returns: pd.Series,
        confidence: float = 0.95,
    ) -> float:
        """
        Historical VaR: sort all observed returns and find the tail cutoff.

        Returns the loss at the (1 - confidence) percentile — a positive
        number representing the fraction of portfolio value at risk.

        Example: VaR = 0.032 means "on 95% of days, you lose less than 3.2%".
        """
        if portfolio_returns.empty:
            raise ValueError("Need at least one return observation")
        # np.percentile with (1 - confidence)*100 gives the left tail
        var = -np.percentile(portfolio_returns, (1 - confidence) * 100)
        return max(var, 0.0)  # clamp — VaR is always non-negative

    # ── Parametric (Variance-Covariance) ──────────────────────────────────────

    @staticmethod
    def parametric(
        portfolio_returns: pd.Series,
        confidence: float = 0.95,
    ) -> float:
        """
        Parametric VaR under normality assumption.

        VaR = -(μ - z_α * σ)

        where μ is the mean daily return, σ is the daily std dev,
        and z_α is the standard normal quantile at confidence level α.

        The z-score for 95% confidence is 1.645; for 99% it's 2.326.
        """
        mu = portfolio_returns.mean()
        sigma = portfolio_returns.std()
        z = stats.norm.ppf(1 - confidence)   # negative (left tail)
        var = -(mu + z * sigma)
        return max(var, 0.0)

    # ── Monte Carlo ────────────────────────────────────────────────────────────

    @staticmethod
    def monte_carlo(
        returns_df: pd.DataFrame,
        weights: np.ndarray,
        confidence: float = 0.95,
        n_simulations: int = 10_000,
    ) -> float:
        """
        Monte Carlo VaR via multivariate normal simulation.

        Algorithm:
          1. Compute mean return vector μ and covariance matrix Σ from history.
          2. Draw N scenarios from MVN(μ, Σ).
          3. Compute portfolio return for each scenario: r_p = w · r.
          4. Sort and take the (1-confidence) percentile.

        Using the covariance matrix preserves cross-asset correlation,
        which is critical when holdings are correlated (e.g. tech stocks).
        """
        mu = returns_df.mean().values
        cov = returns_df.cov().values

        rng = np.random.default_rng(seed=42)  # reproducible
        simulated = rng.multivariate_normal(mu, cov, size=n_simulations)
        portfolio_sim_returns = simulated @ weights

        var = -np.percentile(portfolio_sim_returns, (1 - confidence) * 100)
        return max(var, 0.0)

    # ── Portfolio return series builder ───────────────────────────────────────

    @staticmethod
    def build_portfolio_returns(
        returns_df: pd.DataFrame,
        weights: np.ndarray,
    ) -> pd.Series:
        """
        Compute daily portfolio-level returns as the weighted sum of
        individual asset returns.

        weights must sum to 1 and align with returns_df columns.
        """
        return returns_df @ weights

    @staticmethod
    def compute_weights(
        holdings: list,  # list of Holding ORM objects
        prices: dict[str, pd.Series],
    ) -> dict[str, float]:
        """
        Compute market-value weights for each holding.
        weight_i = (quantity_i * price_i) / total_portfolio_value
        """
        values: dict[str, float] = {}
        for h in holdings:
            ticker = h.ticker
            if ticker in prices and not prices[ticker].empty:
                latest_price = float(prices[ticker].iloc[-1])
                values[ticker] = float(h.quantity) * latest_price

        total = sum(values.values())
        if total == 0:
            raise ValueError("Portfolio has zero total value — check quantities and tickers")

        return {t: v / total for t, v in values.items()}
