# Portfolio Risk Calculator

A REST API for quantitative portfolio risk analysis. Given a portfolio of equity holdings, computes Value at Risk (VaR) via three methods, Sharpe ratio, Beta, max drawdown, and Kelly criterion position sizing using real market data from Yahoo Finance.

## Architecture

```
POST /portfolios/{id}/holdings   Add ticker + quantity
         │
         ▼
GET  /portfolios/{id}/risk
         │
         ├── Market Data Service
         │   ├── Redis cache check (1hr TTL)
         │   └── yfinance fetch (252 trading days of OHLCV)
         │
         ├── Weight Computation   Market-value weights per holding
         │
         ├── VaR Calculator
         │   ├── Historical       Empirical tail percentile
         │   ├── Parametric       Normal distribution (variance-covariance)
         │   └── Monte Carlo      10,000 scenarios from covariance matrix
         │
         └── Risk Engine
             ├── Sharpe Ratio     Annualized excess return / volatility
             ├── Beta             Covariance with SPY benchmark
             ├── Max Drawdown     Peak-to-trough cumulative return decline
             └── Kelly Criterion  Optimal position sizing per holding
```

## Key Engineering Decisions

**Three VaR methods** — Each makes different assumptions and has different failure modes. Historical simulation captures fat tails but is limited by sample size. Parametric is fast but understates tail risk. Monte Carlo captures cross-asset correlation structure and generalizes beyond observed history. Running all three gives a confidence interval on the true risk.

**Log returns** — All calculations use log returns (ln(P_t/P_{t-1})) rather than simple returns. Log returns are additive over time and better approximate continuous compounding, which matters when aggregating across 252 trading days.

**Redis caching** — Market data is cached in Redis with a 1-hour TTL. This reduced risk calculation latency by **80% (119ms → 23ms)** on repeat requests without stale data risk for intraday use.

**Kelly Criterion** — Position sizing uses the fractional Kelly formula (half-Kelly recommended) to balance growth maximization against risk of ruin. Negative Kelly fractions signal assets with insufficient risk-adjusted return at the current risk-free rate.

**Async I/O** — yfinance is synchronous; it's dispatched to a thread pool executor via `asyncio.run_in_executor` to keep the FastAPI event loop unblocked during market data fetches.

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Framework | FastAPI |
| Database | PostgreSQL 16 + async SQLAlchemy |
| Market Data | yfinance (Yahoo Finance) |
| Caching | Redis (1hr TTL) |
| Numerics | NumPy, pandas, scipy |
| Testing | pytest, pytest-asyncio |
| Infrastructure | Docker, Docker Compose |

## Performance

- Cache miss (yfinance fetch): ~119ms
- Cache hit (Redis): ~23ms
- **80% latency reduction** on repeat requests

## Getting Started

**Prerequisites:** Docker, Docker Compose

```bash
git clone https://github.com/KevinLanahan/portfolio-risk
cd portfolio-risk
docker compose up -d

# Verify
curl http://localhost:8082/health
```

## API

### Create a portfolio
```bash
curl -X POST http://localhost:8082/api/v1/portfolios \
  -H "Content-Type: application/json" \
  -d '{"name": "Tech Portfolio", "description": "Big tech + index"}'
```

### Add holdings
```bash
curl -X POST http://localhost:8082/api/v1/portfolios/<id>/holdings \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "quantity": 10, "cost_basis": 150.00}'
```

### Get full risk report
```bash
curl http://localhost:8082/api/v1/portfolios/<id>/risk | python3 -m json.tool
```

### Get VaR by method
```bash
curl "http://localhost:8082/api/v1/portfolios/<id>/var?method=montecarlo&confidence=0.99"
```

### Example response (truncated)
```json
{
  "total_value": 20172.30,
  "var_historical_95": {
    "method": "historical",
    "var_pct": 0.014157,
    "var_dollar": 285.58,
    "interpretation": "With 95% confidence, the portfolio will not lose more than 1.42% ($285.58) in a single trading day."
  },
  "sharpe_ratio": 1.0392,
  "beta": 0.953,
  "max_drawdown": 0.105936,
  "position_sizing": [...]
}
```

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

20 tests covering all three VaR methods, weight computation, portfolio return aggregation, and edge cases (zero value, empty returns, single-asset portfolios).

## Risk Metrics Reference

| Metric | Description |
|---|---|
| Historical VaR | Worst-case loss at confidence level from actual past returns |
| Parametric VaR | Normal distribution approximation — fast, understates tail risk |
| Monte Carlo VaR | Simulated scenarios from historical covariance matrix |
| Sharpe Ratio | (Return - Risk-free rate) / Volatility, annualized |
| Beta | Sensitivity to SPY market moves (>1 = amplifies market) |
| Max Drawdown | Largest peak-to-trough decline in cumulative returns |
| Kelly Fraction | Theoretically optimal position size; half-Kelly recommended |

## Related Projects

- [payment-processor](https://github.com/KevinLanahan/payment-processor) — real-time payment processing with double-entry ledger
- [fraud-detection](https://github.com/KevinLanahan/fraud-detection) — ML fraud scoring pipeline consuming payment events
