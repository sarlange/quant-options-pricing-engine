import numpy as np


def monte_carlo_option_price(S, K, T, r, sigma, simulations=10000, rng=None, return_se=False):
    if rng is None:
        Z = np.random.standard_normal(simulations)
    else:
        Z = rng.standard_normal(simulations)
    ST = S * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)
    payoffs = np.maximum(ST - K, 0)
    discounted = np.exp(-r * T) * payoffs
    option_price = float(np.mean(discounted))
    if return_se:
        se = float(np.std(discounted, ddof=1) / np.sqrt(simulations))
        return round(option_price, 4), se
    return round(option_price, 4)
