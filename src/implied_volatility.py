import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _bs_price_and_vega(S, K, T, r, sigma, option_type="call"):
    """Compute unrounded Black-Scholes option price and Vega."""
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    vega = S * norm.pdf(d1) * sqrt_T
    return float(price), float(vega)


def validate_no_arbitrage(market_price, S, K, T, r, option_type="call"):
    """Validate option inputs and strict no-arbitrage price bounds."""
    if S <= 0 or K <= 0 or T <= 0:
        raise ValueError("S, K, and T must be strictly positive.")

    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError("option_type must be call or put.")

    discounted_K = K * np.exp(-r * T)
    if opt == "call":
        lower = max(0.0, S - discounted_K)
        upper = float(S)
    else:
        lower = max(0.0, discounted_K - S)
        upper = float(discounted_K)

    if not (lower < market_price < upper):
        raise ValueError(
            f"Market price {market_price:.6f} violates no-arbitrage bounds "
            f"({lower:.6f}, {upper:.6f}) for {opt} option."
        )


def implied_volatility(
    market_price,
    S,
    K,
    T,
    r,
    option_type="call",
    sigma_0=0.2,
    tol=1e-6,
    max_iter=100,
):
    """Solve for implied volatility using Newton-Raphson with Brentq fallback."""
    opt = option_type.lower()
    validate_no_arbitrage(market_price, S, K, T, r, opt)

    sigma = float(sigma_0)
    use_brentq = False

    for i in range(1, max_iter + 1):
        price, vega = _bs_price_and_vega(S, K, T, r, sigma, opt)
        diff = price - market_price

        if abs(diff) < tol:
            return {
                "implied_volatility": float(sigma),
                "method": "newton",
                "iterations": i - 1,
            }

        if abs(vega) < 1e-8:
            use_brentq = True
            break

        sigma_next = sigma - diff / vega
        if not np.isfinite(sigma_next) or sigma_next <= 0:
            use_brentq = True
            break

        sigma = sigma_next
    else:
        use_brentq = True

    if use_brentq:
        def objective(vol):
            p, _ = _bs_price_and_vega(S, K, T, r, vol, opt)
            return p - market_price

        vol_sol, res = brentq(objective, 1e-6, 5.0, xtol=tol, rtol=tol, full_output=True)
        return {
            "implied_volatility": float(vol_sol),
            "method": "brentq",
            "iterations": int(res.iterations),
        }
