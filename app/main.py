import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.database import init_db
from app.routers import portfolios, risk

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    logger.info("Portfolio risk service ready on port 8082")
    yield
    logger.info("Portfolio risk service stopped")


app = FastAPI(
    title="Portfolio Risk Calculator",
    description=(
        "Calculates Value at Risk (VaR), Sharpe ratio, Beta, max drawdown, "
        "and Kelly criterion position sizing for equity portfolios using real market data."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(portfolios.router)
app.include_router(risk.router)


@app.get("/health")
async def health():
    return {"status": "ok"}
