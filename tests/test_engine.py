import numpy as np
import pytest

from src.black_scholes import black_scholes_price
from src.greeks import calculate_greeks
from src.implied_volatility import _bs_price_and_vega, implied_volatility
from src.monte_carlo import monte_carlo_option_price


def test_black_scholes_benchmarks():
    call_price = black_scholes_price(100, 100, 1, 0.05, 0.2, "call")
    put_price = black_scholes_price(100, 100, 1, 0.05, 0.2, "put")
    assert abs(call_price - 10.4506) < 1e-4
    assert abs(put_price - 5.5735) < 1e-4


@pytest.mark.parametrize("K", [80, 100, 120])
@pytest.mark.parametrize("T", [0.25, 1.0, 2.0])
@pytest.mark.parametrize("sigma", [0.15, 0.30, 0.50])
def test_put_call_parity(K, T, sigma):
    S = 100.0
    r = 0.05
    call_p = black_scholes_price(S, K, T, r, sigma, "call")
    put_p = black_scholes_price(S, K, T, r, sigma, "put")
    parity_rhs = S - K * np.exp(-r * T)
    assert abs((call_p - put_p) - parity_rhs) < 2e-4


@pytest.mark.parametrize("K", [85, 100, 115])
@pytest.mark.parametrize("sigma", [0.15, 0.35])
def test_greek_invariants(K, sigma):
    S, T, r = 100.0, 1.0, 0.05
    call_g = calculate_greeks(S, K, T, r, sigma, option_type="call")
    put_g = calculate_greeks(S, K, T, r, sigma, option_type="put")

    assert 0.0 <= call_g["Delta"] <= 1.0
    assert -1.0 <= put_g["Delta"] <= 0.0
    assert abs((call_g["Delta"] - put_g["Delta"]) - 1.0) <= 1e-4
    assert call_g["Gamma"] > 0.0
    assert call_g["Vega"] > 0.0
    assert call_g["Gamma"] == put_g["Gamma"]


@pytest.mark.parametrize("true_sigma", [0.15, 0.35, 0.80])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_iv_recovery(true_sigma, option_type):
    S, K, T, r = 100.0, 105.0, 1.0, 0.05
    market_price, _ = _bs_price_and_vega(S, K, T, r, true_sigma, option_type)
    res = implied_volatility(market_price, S, K, T, r, option_type=option_type)
    assert abs(res["implied_volatility"] - true_sigma) < 1e-5
    assert res["method"] == "newton"


def test_iv_no_arbitrage_raises():
    S, K, T, r = 100.0, 90.0, 1.0, 0.05
    call_lower = max(0.0, S - K * np.exp(-r * T))
    put_upper = K * np.exp(-r * T)

    with pytest.raises(ValueError):
        implied_volatility(call_lower - 0.1, S, K, T, r, option_type="call")
    with pytest.raises(ValueError):
        implied_volatility(S + 1.0, S, K, T, r, option_type="call")
    with pytest.raises(ValueError):
        implied_volatility(-1.0, S, K, T, r, option_type="put")
    with pytest.raises(ValueError):
        implied_volatility(put_upper + 0.1, S, K, T, r, option_type="put")


def test_iv_deep_otm_brentq_fallback():
    S, K, T, r, true_sigma = 100.0, 250.0, 0.25, 0.05, 1.20
    market_price, _ = _bs_price_and_vega(S, K, T, r, true_sigma, "call")
    res = implied_volatility(market_price, S, K, T, r, option_type="call", sigma_0=0.20)
    assert res["method"] == "brentq"
    assert abs(res["implied_volatility"] - true_sigma) < 1e-5
    assert res["iterations"] > 0


def test_monte_carlo_convergence():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    bs_price = black_scholes_price(S, K, T, r, sigma, "call")

    rng = np.random.default_rng(42)
    p_small, se_small = monte_carlo_option_price(S, K, T, r, sigma, simulations=1_000, rng=rng, return_se=True)
    p_med, se_med = monte_carlo_option_price(S, K, T, r, sigma, simulations=10_000, rng=rng, return_se=True)
    p_large, se_large = monte_carlo_option_price(S, K, T, r, sigma, simulations=100_000, rng=rng, return_se=True)

    assert se_large < se_med < se_small
    assert abs(p_large - bs_price) < 3.0 * se_large
    assert abs(p_large - bs_price) < abs(p_small - bs_price)
