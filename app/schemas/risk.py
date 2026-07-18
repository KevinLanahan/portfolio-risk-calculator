from datetime import datetime
from decimal import Decimal
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field


class VaRResult(BaseModel):
    """Value at Risk expressed as both a fraction and dollar amount."""
    confidence: float
    method: str
    var_pct: float = Field(..., description="VaR as fraction of portfolio (e.g. 0.032 = 3.2% loss)")
    var_dollar: float = Field(..., description="VaR in dollar terms at current portfolio value")
    interpretation: str


class PositionSizing(BaseModel):
    ticker: str
    current_weight: float = Field(..., description="Current portfolio weight (0-1)")
    kelly_fraction: float = Field(..., description="Full Kelly criterion optimal fraction")
    half_kelly: float = Field(..., description="Half-Kelly (recommended — reduces ruin risk)")
    expected_annual_return: float
    annual_volatility: float
    recommendation: str


class RiskMetrics(BaseModel):
    """Full risk report for a portfolio."""
    portfolio_id: UUID
    calculated_at: datetime
    total_value: float

    # VaR — all three methods at 95% and 99%
    var_historical_95: VaRResult
    var_historical_99: VaRResult
    var_parametric_95: VaRResult
    var_parametric_99: VaRResult
    var_montecarlo_95: VaRResult
    var_montecarlo_99: VaRResult

    # Portfolio-level stats
    annualized_return: float = Field(..., description="Annualized portfolio return")
    annualized_volatility: float = Field(..., description="Annualized portfolio volatility (std dev)")
    sharpe_ratio: float = Field(..., description="Sharpe ratio vs risk-free rate")
    beta: float = Field(..., description="Portfolio beta vs SPY benchmark")
    max_drawdown: float = Field(..., description="Maximum peak-to-trough drawdown fraction")

    # Per-holding metrics
    position_sizing: list[PositionSizing]

    lookback_days: int
    tickers_used: list[str]


class VaRRequest(BaseModel):
    method: str = Field(default="historical", pattern="^(historical|parametric|montecarlo)$")
    confidence: float = Field(default=0.95, ge=0.9, le=0.999)
