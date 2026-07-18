import redis.asyncio as aioredis
from app.config import get_settings
from app.services.market_data import MarketDataService
from app.services.risk_engine import RiskEngine

settings = get_settings()

_redis_client: aioredis.Redis | None = None
_market_data_service: MarketDataService | None = None
_risk_engine: RiskEngine | None = None


def get_redis() -> aioredis.Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = aioredis.from_url(settings.redis_url, decode_responses=True)
    return _redis_client


def get_market_data_service() -> MarketDataService:
    global _market_data_service
    if _market_data_service is None:
        _market_data_service = MarketDataService(get_redis())
    return _market_data_service


def get_risk_engine() -> RiskEngine:
    global _risk_engine
    if _risk_engine is None:
        _risk_engine = RiskEngine(get_market_data_service())
    return _risk_engine
