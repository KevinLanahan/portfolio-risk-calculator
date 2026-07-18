from datetime import datetime
from decimal import Decimal
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class HoldingCreate(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=10, description="Stock ticker symbol (e.g. AAPL)")
    quantity: Decimal = Field(..., gt=0, description="Number of shares held")
    cost_basis: Optional[Decimal] = Field(None, gt=0, description="Average cost per share (optional)")

    @field_validator("ticker")
    @classmethod
    def uppercase_ticker(cls, v: str) -> str:
        return v.upper().strip()


class HoldingOut(BaseModel):
    id: UUID
    ticker: str
    quantity: Decimal
    cost_basis: Optional[Decimal]
    created_at: datetime

    model_config = {"from_attributes": True}


class PortfolioCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: Optional[str] = None
    currency: str = Field(default="USD", min_length=3, max_length=3)


class PortfolioOut(BaseModel):
    id: UUID
    name: str
    description: Optional[str]
    currency: str
    created_at: datetime
    updated_at: datetime
    holdings: list[HoldingOut] = []

    model_config = {"from_attributes": True}
