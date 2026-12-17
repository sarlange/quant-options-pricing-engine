# quant-options-pricing-engine
A Python quantitative finance toolkit for pricing options, calculating Greeks, estimating implied volatility, and running Monte Carlo simulations.

# Quant Options Pricing Engine

A quantitative finance project that implements:

- Black-Scholes Option Pricing
- Option Greeks
- Monte Carlo Simulation
- Interactive Streamlit Dashboard

## Features

### Black-Scholes Model
Calculates theoretical European option prices.

### Greeks
Measures option sensitivity:
- Delta
- Gamma
- Vega
- Theta
- Rho

### Monte Carlo Simulation
Simulates thousands of future stock price paths to estimate option value.

## Technologies

- Python
- NumPy
- SciPy
- Streamlit

## Future Enhancements

- Binomial Tree Pricing
- Historical Volatility Analysis
- Live Market Data Integration

## Math & Architecture

`Black-Scholes -> Greeks -> Monte Carlo -> Implied Volatility`

1. **Black-Scholes (`src/black_scholes.py`):** Closed-form European call and put pricing.
2. **Greeks (`src/greeks.py`):** Analytical sensitivities (Delta, Gamma, Vega, Theta, Rho) for calls and puts.
3. **Monte Carlo (`src/monte_carlo.py`):** Geometric Brownian Motion simulation with standard error estimation.
4. **Implied Volatility (`src/implied_volatility.py`):** Validates strict no-arbitrage bounds, then solves via Newton-Raphson with a `scipy.optimize.brentq` fallback on `[1e-6, 5.0]` when Vega approaches zero (e.g., deep OTM or short-dated options), steps become non-positive, or Newton-Raphson does not converge.

## Testing

Run the automated test suite:

```bash
pytest -v
```

Verified invariants:
- Black-Scholes benchmark prices (`S=100, K=100, T=1, r=0.05, sigma=0.2`)
- Put-call parity (`C - P = S - K * exp(-r * T)`) across strikes, maturities, and volatilities
- Greek bounds and identities (Call/Put Delta, `Delta_call - Delta_put = 1`, positive Gamma/Vega, `Gamma_call = Gamma_put`)
- Implied volatility recovery, strict no-arbitrage `ValueError` checks, and `brentq` fallback on deep OTM options
- Deterministic Monte Carlo convergence (`np.random.default_rng(42)`) within 3 standard errors of Black-Scholes
