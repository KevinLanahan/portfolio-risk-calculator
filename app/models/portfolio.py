"""
SQLAlchemy models for portfolio risk service.

Portfolio  1──* Holding       (user-defined positions)
Portfolio  1──* RiskSnapshot  (cached calculation results)
"""

import uuid
from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import (
    UUID, Boolean, DateTime, ForeignKey, Integer, Numeric, String, Text
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Portfolio(Base):
    __tablename__ = "portfolios"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="USD")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    holdings: Mapped[list["Holding"]] = relationship(
        "Holding", back_populates="portfolio", cascade="all, delete-orphan"
    )
    risk_snapshots: Mapped[list["RiskSnapshot"]] = relationship(
        "RiskSnapshot", back_populates="portfolio", cascade="all, delete-orphan"
    )


class Holding(Base):
    __tablename__ = "holdings"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    portfolio_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("portfolios.id", ondelete="CASCADE"), nullable=False
    )
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    quantity: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False)
    cost_basis: Mapped[Decimal | None] = mapped_column(Numeric(18, 4), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    portfolio: Mapped["Portfolio"] = relationship("Portfolio", back_populates="holdings")


class RiskSnapshot(Base):
    """
    Cached output of a full risk calculation run.
    Storing snapshots lets us show historical risk evolution and avoids
    re-fetching market data on every request.
    """
    __tablename__ = "risk_snapshots"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    portfolio_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("portfolios.id", ondelete="CASCADE"), nullable=False
    )
    calculated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    # Portfolio value at time of calculation
    total_value: Mapped[Decimal | None] = mapped_column(Numeric(18, 4), nullable=True)

    # VaR results (as fraction of portfolio, e.g. 0.032 = 3.2% loss)
    var_historical_95: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    var_historical_99: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    var_parametric_95: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    var_parametric_99: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    var_montecarlo_95: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    var_montecarlo_99: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)

    # Return / risk ratios
    sharpe_ratio: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    beta: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    annualized_return: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    annualized_volatility: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    max_drawdown: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)

    # Lookback used
    lookback_days: Mapped[int] = mapped_column(Integer, default=252)

    portfolio: Mapped["Portfolio"] = relationship("Portfolio", back_populates="risk_snapshots")
