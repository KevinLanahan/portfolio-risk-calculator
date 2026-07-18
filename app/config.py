from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str
    sync_database_url: str
    redis_url: str = "redis://localhost:6381"

    risk_free_rate: float = 0.05
    var_confidence: float = 0.95
    var_lookback_days: int = 252
    monte_carlo_simulations: int = 10_000
    market_data_cache_ttl: int = 3600
    benchmark_ticker: str = "SPY"

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache
def get_settings() -> Settings:
    return Settings()
