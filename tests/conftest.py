import os

os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./test.db")
os.environ.setdefault("SYNC_DATABASE_URL", "sqlite:///./test.db")
os.environ.setdefault("REDIS_URL", "redis://localhost:6381")
os.environ.setdefault("RISK_FREE_RATE", "0.05")
os.environ.setdefault("VAR_CONFIDENCE", "0.95")
os.environ.setdefault("VAR_LOOKBACK_DAYS", "252")
os.environ.setdefault("MONTE_CARLO_SIMULATIONS", "1000")  # smaller for tests
os.environ.setdefault("MARKET_DATA_CACHE_TTL", "3600")
os.environ.setdefault("BENCHMARK_TICKER", "SPY")
