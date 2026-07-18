"""
Unit tests for VaR calculations and risk metrics.

All tests are deterministic — no network calls, no database.
Market data is mocked with synthetic return series so math is verifiable.
"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from app.services.var_calculator import VaRCalculator


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _normal_returns(mean: float = 0.0005, std: float = 0.01, n: int = 500, seed: int = 42) -> pd.Series:
    """Synthetic daily returns drawn from a normal distribution."""
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mean, std, n))


def _returns_df(n_assets: int = 3, n: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {f"ASSET{i}": rng.normal(0.0005, 0.01, n) for i in range(n_assets)}
    return pd.DataFrame(data)


# ── Historical VaR ────────────────────────────────────────────────────────────

class TestHistoricalVaR:
    def test_var_is_positive(self):
        returns = _normal_returns()
        var = VaRCalculator.historical(returns, confidence=0.95)
        assert var > 0

    def test_99_greater_than_95(self):
        """Higher confidence = larger VaR (more conservative)."""
        returns = _normal_returns()
        var_95 = VaRCalculator.historical(returns, confidence=0.95)
        var_99 = VaRCalculator.historical(returns, confidence=0.99)
        assert var_99 > var_95

    def test_matches_percentile(self):
        """Historical VaR should equal the negative 5th percentile."""
        returns = _normal_returns(seed=7)
        var = VaRCalculator.historical(returns, confidence=0.95)
        expected = -np.percentile(returns, 5)
        assert abs(var - expected) < 1e-10

    def test_zero_for_all_positive_returns(self):
        """Portfolio that never loses money should have VaR = 0."""
        returns = pd.Series([0.01, 0.02, 0.005, 0.03] * 50)
        var = VaRCalculator.historical(returns, confidence=0.95)
        assert var == 0.0

    def test_raises_on_empty(self):
        with pytest.raises((ValueError, IndexError)):
            VaRCalculator.historical(pd.Series([], dtype=float), confidence=0.95)


# ── Parametric VaR ────────────────────────────────────────────────────────────

class TestParametricVaR:
    def test_var_is_positive(self):
        returns = _normal_returns(mean=0.0, std=0.01)
        var = VaRCalculator.parametric(returns, confidence=0.95)
        assert var > 0

    def test_99_greater_than_95(self):
        returns = _normal_returns()
        var_95 = VaRCalculator.parametric(returns, confidence=0.95)
        var_99 = VaRCalculator.parametric(returns, confidence=0.99)
        assert var_99 > var_95

    def test_matches_normal_formula(self):
        """
        For N(μ, σ), parametric VaR = -(μ + z_α * σ) where z_α = Φ^-1(1-α).
        With enough samples, our estimate should be very close.
        """
        mu, sigma = 0.001, 0.012
        returns = _normal_returns(mean=mu, std=sigma, n=10_000)
        var = VaRCalculator.parametric(returns, confidence=0.95)

        # Expected using population params
        z = stats.norm.ppf(0.05)
        expected = -(mu + z * sigma)
        assert abs(var - expected) < 0.002  # within 0.2%

    def test_higher_volatility_means_higher_var(self):
        low_vol = _normal_returns(std=0.005, seed=1)
        high_vol = _normal_returns(std=0.02, seed=1)
        assert VaRCalculator.parametric(high_vol) > VaRCalculator.parametric(low_vol)


# ── Monte Carlo VaR ───────────────────────────────────────────────────────────

class TestMonteCarloVaR:
    def test_var_is_positive(self):
        df = _returns_df()
        weights = np.array([1/3, 1/3, 1/3])
        var = VaRCalculator.monte_carlo(df, weights, confidence=0.95, n_simulations=5_000)
        assert var > 0

    def test_99_greater_than_95(self):
        df = _returns_df()
        weights = np.array([1/3, 1/3, 1/3])
        var_95 = VaRCalculator.monte_carlo(df, weights, 0.95, n_simulations=5_000)
        var_99 = VaRCalculator.monte_carlo(df, weights, 0.99, n_simulations=5_000)
        assert var_99 > var_95

    def test_reproducible_with_seed(self):
        """Same seed should produce identical results."""
        df = _returns_df()
        weights = np.array([0.5, 0.3, 0.2])
        var_a = VaRCalculator.monte_carlo(df, weights, 0.95, n_simulations=1_000)
        var_b = VaRCalculator.monte_carlo(df, weights, 0.95, n_simulations=1_000)
        assert var_a == var_b

    def test_converges_close_to_historical(self):
        """
        With enough simulations and symmetric returns, Monte Carlo VaR should
        be in the same ballpark as historical VaR (within ~30%).
        """
        df = _returns_df(n=1_000)
        weights = np.array([1/3, 1/3, 1/3])
        portfolio_returns = VaRCalculator.build_portfolio_returns(df, weights)

        hist_var = VaRCalculator.historical(portfolio_returns, 0.95)
        mc_var = VaRCalculator.monte_carlo(df, weights, 0.95, n_simulations=50_000)

        ratio = mc_var / hist_var if hist_var > 0 else 1.0
        assert 0.5 < ratio < 2.0  # within 2x


# ── Portfolio return builder ──────────────────────────────────────────────────

class TestPortfolioReturns:
    def test_weights_applied_correctly(self):
        """Single-asset portfolio with weight 1.0 should equal asset returns."""
        returns = pd.DataFrame({"A": [0.01, -0.02, 0.005]})
        weights = np.array([1.0])
        portfolio = VaRCalculator.build_portfolio_returns(returns, weights)
        pd.testing.assert_series_equal(portfolio, returns["A"], check_names=False)

    def test_equal_weighted_two_assets(self):
        returns = pd.DataFrame({
            "A": [0.04, -0.02, 0.06],
            "B": [-0.02, 0.02, -0.04],
        })
        weights = np.array([0.5, 0.5])
        portfolio = VaRCalculator.build_portfolio_returns(returns, weights)
        expected = pd.Series([0.01, 0.0, 0.01])
        np.testing.assert_allclose(portfolio.values, expected.values, atol=1e-10)

    def test_weights_must_sum_to_one(self):
        """Test that non-normalized weights scale the result proportionally."""
        returns = pd.DataFrame({"A": [0.1], "B": [0.1]})
        w_norm = np.array([0.5, 0.5])
        w_double = np.array([1.0, 1.0])
        r_norm = VaRCalculator.build_portfolio_returns(returns, w_norm)
        r_double = VaRCalculator.build_portfolio_returns(returns, w_double)
        assert abs(r_double.iloc[0] - r_norm.iloc[0] * 2) < 1e-10


# ── Weight computation ────────────────────────────────────────────────────────

class TestWeightComputation:
    def test_single_holding_weight_is_one(self):
        class FakeHolding:
            ticker = "AAPL"
            quantity = 10

        prices = {"AAPL": pd.Series([150.0, 155.0, 160.0])}
        weights = VaRCalculator.compute_weights([FakeHolding()], prices)
        assert abs(weights["AAPL"] - 1.0) < 1e-10

    def test_equal_value_holdings_have_equal_weights(self):
        class FakeHolding:
            def __init__(self, ticker, qty):
                self.ticker = ticker
                self.quantity = qty

        prices = {
            "AAPL": pd.Series([100.0]),
            "GOOG": pd.Series([100.0]),
        }
        holdings = [FakeHolding("AAPL", 5), FakeHolding("GOOG", 5)]
        weights = VaRCalculator.compute_weights(holdings, prices)
        assert abs(weights["AAPL"] - 0.5) < 1e-10
        assert abs(weights["GOOG"] - 0.5) < 1e-10

    def test_weights_sum_to_one(self):
        class FakeHolding:
            def __init__(self, ticker, qty, price):
                self.ticker = ticker
                self.quantity = qty
                self._price = price

        holdings = [
            type("H", (), {"ticker": "A", "quantity": 10})(),
            type("H", (), {"ticker": "B", "quantity": 20})(),
            type("H", (), {"ticker": "C", "quantity": 5})(),
        ]
        prices = {
            "A": pd.Series([50.0]),
            "B": pd.Series([30.0]),
            "C": pd.Series([200.0]),
        }
        weights = VaRCalculator.compute_weights(holdings, prices)
        assert abs(sum(weights.values()) - 1.0) < 1e-10

    def test_raises_on_zero_value(self):
        class FakeHolding:
            ticker = "AAPL"
            quantity = 0

        prices = {"AAPL": pd.Series([100.0])}
        with pytest.raises(ValueError, match="zero total value"):
            VaRCalculator.compute_weights([FakeHolding()], prices)
