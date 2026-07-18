from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.database import get_db
from app.models.portfolio import Portfolio, Holding
from app.schemas.portfolio import PortfolioCreate, PortfolioOut, HoldingCreate, HoldingOut

router = APIRouter(prefix="/api/v1/portfolios", tags=["portfolios"])


@router.post("", response_model=PortfolioOut, status_code=201)
async def create_portfolio(body: PortfolioCreate, db: AsyncSession = Depends(get_db)):
    portfolio = Portfolio(**body.model_dump())
    db.add(portfolio)
    await db.commit()
    # Re-fetch with holdings eagerly loaded — db.refresh() doesn't load relationships
    return await _get_or_404(portfolio.id, db)


@router.get("", response_model=list[PortfolioOut])
async def list_portfolios(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Portfolio).options(selectinload(Portfolio.holdings)).order_by(Portfolio.created_at.desc())
    )
    return result.scalars().all()


@router.get("/{portfolio_id}", response_model=PortfolioOut)
async def get_portfolio(portfolio_id: UUID, db: AsyncSession = Depends(get_db)):
    portfolio = await _get_or_404(portfolio_id, db)
    return portfolio


@router.delete("/{portfolio_id}", status_code=204)
async def delete_portfolio(portfolio_id: UUID, db: AsyncSession = Depends(get_db)):
    portfolio = await _get_or_404(portfolio_id, db)
    await db.delete(portfolio)
    await db.commit()


@router.post("/{portfolio_id}/holdings", response_model=HoldingOut, status_code=201)
async def add_holding(
    portfolio_id: UUID,
    body: HoldingCreate,
    db: AsyncSession = Depends(get_db),
):
    await _get_or_404(portfolio_id, db)
    holding = Holding(portfolio_id=portfolio_id, **body.model_dump())
    db.add(holding)
    await db.commit()
    await db.refresh(holding)
    return holding  # HoldingOut has no nested relationships, refresh is fine here


@router.delete("/{portfolio_id}/holdings/{holding_id}", status_code=204)
async def remove_holding(
    portfolio_id: UUID,
    holding_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Holding).where(Holding.id == holding_id, Holding.portfolio_id == portfolio_id)
    )
    holding = result.scalar_one_or_none()
    if not holding:
        raise HTTPException(status_code=404, detail="Holding not found")
    await db.delete(holding)
    await db.commit()


async def _get_or_404(portfolio_id: UUID, db: AsyncSession) -> Portfolio:
    result = await db.execute(
        select(Portfolio)
        .options(selectinload(Portfolio.holdings))
        .where(Portfolio.id == portfolio_id)
    )
    portfolio = result.scalar_one_or_none()
    if not portfolio:
        raise HTTPException(status_code=404, detail="Portfolio not found")
    return portfolio
