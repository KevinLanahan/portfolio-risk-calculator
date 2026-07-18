from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.config import get_settings
from app.database import get_db
from app.dependencies import get_risk_engine
from app.models.portfolio import Portfolio
from app.schemas.risk import RiskMetrics, VaRResult
from app.services.risk_engine import RiskEngine

router = APIRouter(prefix="/api/v1/portfolios", tags=["risk"])
settings = get_settings()


@router.get("/{portfolio_id}/risk", response_model=RiskMetrics)
async def get_risk_metrics(
    portfolio_id: UUID,
    lookback_days: int = Query(default=252, ge=30, le=1260, description="Trading days of history"),
    db: AsyncSession = Depends(get_db),
    engine: RiskEngine = Depends(get_risk_engine),
):
    """
    Full risk report: all VaR methods, Sharpe, Beta, max drawdown, and
    Kelly criterion position sizing for each holding.

    Market data is fetched from Yahoo Finance and cached in Redis for 1 hour.
    """
    portfolio = await _get_portfolio(portfolio_id, db)
    try:
        return await engine.compute(portfolio, lookback_days=lookback_days)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Market data error: {e}")


@router.get("/{portfolio_id}/var", response_model=VaRResult)
async def get_var(
    portfolio_id: UUID,
    method: str = Query(default="historical", pattern="^(historical|parametric|montecarlo)$"),
    confidence: float = Query(default=0.95, ge=0.9, le=0.999),
    lookback_days: int = Query(default=252, ge=30, le=1260),
    db: AsyncSession = Depends(get_db),
    engine: RiskEngine = Depends(get_risk_engine),
):
    """
    Single VaR calculation by method.

    Methods:
    - **historical** — actual worst-case percentile from historical returns
    - **parametric** — assumes normal distribution (fast, understates tail risk)
    - **montecarlo** — 10k simulations from historical covariance matrix
    """
    portfolio = await _get_portfolio(portfolio_id, db)
    try:
        metrics = await engine.compute(portfolio, lookback_days=lookback_days)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Market data error: {e}")

    conf_key = int(confidence * 100)
    attr = f"var_{method}_{conf_key}"

    # Map to nearest available (95 or 99)
    nearest = 95 if abs(confidence - 0.95) < abs(confidence - 0.99) else 99
    attr = f"var_{method}_{nearest}"

    result = getattr(metrics, attr, None)
    if result is None:
        raise HTTPException(status_code=400, detail=f"Unknown VaR method/confidence: {method}/{confidence}")
    return result


async def _get_portfolio(portfolio_id: UUID, db: AsyncSession) -> Portfolio:
    result = await db.execute(
        select(Portfolio)
        .options(selectinload(Portfolio.holdings))
        .where(Portfolio.id == portfolio_id)
    )
    portfolio = result.scalar_one_or_none()
    if not portfolio:
        raise HTTPException(status_code=404, detail="Portfolio not found")
    if not portfolio.holdings:
        raise HTTPException(status_code=422, detail="Portfolio has no holdings — add positions first")
    return portfolio
