"""
Market data service — yfinance with Redis caching.

Strategy:
  1. Check Redis for cached price series (TTL = MARKET_DATA_CACHE_TTL, default 1hr).
  2. On miss, fetch from yfinance and cache the result.
  3. Return a dict of {ticker: pd.Series of daily adjusted close prices}.

This avoids hammering the Yahoo Finance API on every risk calculation
while keeping data reasonably fresh for intraday use.
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from typing import Optional

import pandas as pd
import redis.asyncio as aioredis
import yfinance as yf

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class MarketDataService:
    def __init__(self, redis_client: aioredis.Redis):
        self._redis = redis_client

    # ── Public API ─────────────────────────────────────────────────────────────

    async def get_prices(
        self,
        tickers: list[str],
        lookback_days: int = 252,
    ) -> dict[str, pd.Series]:
        """
        Return daily adjusted-close price series for each ticker.
        Raises ValueError if any ticker returns no data.
        """
        result: dict[str, pd.Series] = {}
        missing: list[str] = []

        for ticker in tickers:
            cached = await self._get_cached(ticker, lookback_days)
            if cached is not None:
                result[ticker] = cached
            else:
                missing.append(ticker)

        if missing:
            fetched = await self._fetch_from_yfinance(missing, lookback_days)
            for ticker, series in fetched.items():
                await self._set_cached(ticker, lookback_days, series)
                result[ticker] = series

        # Validate all tickers returned data
        empty = [t for t, s in result.items() if s.empty]
        if empty:
            raise ValueError(f"No market data found for tickers: {empty}. Check that symbols are valid.")

        return result

    async def get_returns(
        self,
        tickers: list[str],
        lookback_days: int = 252,
    ) -> pd.DataFrame:
        """
        Return daily log returns as a DataFrame (columns = tickers).
        Log returns are used for VaR because they're additive over time
        and better approximate continuous compounding.
        """
        import numpy as np

        prices = await self.get_prices(tickers, lookback_days)
        price_df = pd.DataFrame(prices).dropna()
        # Log returns: ln(P_t / P_{t-1})
        return np.log(price_df / price_df.shift(1)).dropna()

    # ── Cache helpers ──────────────────────────────────────────────────────────

    def _cache_key(self, ticker: str, lookback_days: int) -> str:
        return f"market_data:{ticker}:{lookback_days}"

    async def _get_cached(self, ticker: str, lookback_days: int) -> Optional[pd.Series]:
        try:
            raw = await self._redis.get(self._cache_key(ticker, lookback_days))
            if raw is None:
                return None
            data = json.loads(raw)
            series = pd.Series(data["prices"], index=pd.to_datetime(data["dates"]))
            logger.debug("Cache hit for %s (%d days)", ticker, lookback_days)
            return series
        except Exception as e:
            logger.warning("Redis cache read failed for %s: %s", ticker, e)
            return None

    async def _set_cached(self, ticker: str, lookback_days: int, series: pd.Series) -> None:
        try:
            payload = json.dumps({
                "dates": [d.isoformat() for d in series.index],
                "prices": list(series.values),
            })
            await self._redis.setex(
                self._cache_key(ticker, lookback_days),
                settings.market_data_cache_ttl,
                payload,
            )
            logger.debug("Cached %s (%d days, %d points)", ticker, lookback_days, len(series))
        except Exception as e:
            logger.warning("Redis cache write failed for %s: %s", ticker, e)

    # ── yfinance fetch ─────────────────────────────────────────────────────────

    async def _fetch_from_yfinance(
        self,
        tickers: list[str],
        lookback_days: int,
    ) -> dict[str, pd.Series]:
        """
        Fetch adjusted close prices from Yahoo Finance.
        yfinance is synchronous; running it in a thread pool keeps the
        event loop unblocked.
        """
        import asyncio

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._sync_fetch, tickers, lookback_days)

    def _sync_fetch(self, tickers: list[str], lookback_days: int) -> dict[str, pd.Series]:
        end = date.today()
        # Add buffer for weekends/holidays — fetch ~40% more calendar days
        start = end - timedelta(days=int(lookback_days * 1.4))

        logger.info("Fetching %s from yfinance (%s to %s)", tickers, start, end)
        raw = yf.download(
            tickers=tickers,
            start=start.isoformat(),
            end=end.isoformat(),
            auto_adjust=True,
            progress=False,
            threads=True,
        )

        result: dict[str, pd.Series] = {}
        if isinstance(raw.columns, pd.MultiIndex):
            # Multiple tickers — columns are (field, ticker)
            close = raw["Close"]
            for ticker in tickers:
                if ticker in close.columns:
                    series = close[ticker].dropna()
                    result[ticker] = series.tail(lookback_days)
        else:
            # Single ticker
            if "Close" in raw.columns:
                result[tickers[0]] = raw["Close"].dropna().tail(lookback_days)

        return result
