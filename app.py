import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.black_scholes import black_scholes_price
from src.greeks import calculate_greeks
from src.implied_volatility import implied_volatility
from src.monte_carlo import monte_carlo_option_price

st.set_page_config(page_title="Quant Options Pricing Engine", layout="wide")
st.title("Quant Options Pricing Engine")
st.write("Interactive Black-Scholes, Greeks, Monte Carlo, and Implied Volatility Tool")

st.sidebar.header("Option Parameters")
S = st.sidebar.number_input("Spot Price (S)", value=100.0)
K = st.sidebar.number_input("Strike Price (K)", value=100.0)
T = st.sidebar.number_input("Time to Maturity (T in years)", value=1.0, min_value=0.01)
r = st.sidebar.number_input("Risk-Free Rate (r)", value=0.05, format="%.4f")
sigma = st.sidebar.number_input("Volatility (sigma)", value=0.20, min_value=0.01, format="%.4f")
option_type = st.sidebar.selectbox("Option Type", ["Call", "Put"])
simulations = st.sidebar.slider("Monte Carlo Simulations", 1000, 50000, 10000, step=1000)

bs_price = black_scholes_price(S, K, T, r, sigma, option_type.lower())
mc_price = monte_carlo_option_price(S, K, T, r, sigma, simulations)

col1, col2 = st.columns(2)
col1.metric("Black-Scholes Price", f"${bs_price}")
col2.metric("Monte Carlo Call Estimate", f"${mc_price}")

st.subheader("Option Greeks")
greeks = calculate_greeks(S, K, T, r, sigma, option_type=option_type.lower())
st.dataframe(pd.DataFrame([greeks]))

st.divider()
st.subheader("Implied Volatility Solver")
market_price = st.number_input(
    "Market Option Price",
    min_value=0.0,
    value=float(bs_price),
    step=0.1,
    format="%.4f",
)
try:
    iv_res = implied_volatility(market_price, S, K, T, r, option_type=option_type.lower())
    iv_col1, iv_col2, iv_col3 = st.columns(3)
    iv_col1.metric("Implied Volatility", f"{iv_res['implied_volatility'] * 100:.2f}%")
    iv_col2.metric("Solver Method", iv_res["method"])
    iv_col3.metric("Iterations", iv_res["iterations"])
except ValueError as exc:
    st.warning(f"Invalid market price: {exc}")

st.divider()
st.subheader("Monte Carlo Convergence")
sim_counts = [500, 1000, 2500, 5000, 10000, 25000, 50000]
rng = np.random.default_rng(42)
est_prices = []
lower_ci = []
upper_ci = []
for n in sim_counts:
    est, se = monte_carlo_option_price(S, K, T, r, sigma, simulations=n, rng=rng, return_se=True)
    est_prices.append(est)
    lower_ci.append(est - 1.96 * se)
    upper_ci.append(est + 1.96 * se)

exact_bs_call = black_scholes_price(S, K, T, r, sigma, "call")
fig_mc, ax_mc = plt.subplots()
ax_mc.plot(sim_counts, est_prices, marker="o", label="Monte Carlo Estimate")
ax_mc.fill_between(sim_counts, lower_ci, upper_ci, alpha=0.2, label="±1.96 × SE (95% CI)")
ax_mc.axhline(exact_bs_call, color="red", linestyle="--", label=f"Exact BS Call (${exact_bs_call:.4f})")
ax_mc.set_xscale("log")
ax_mc.set_xlabel("Number of Simulations (log scale)")
ax_mc.set_ylabel("Call Option Price ($)")
ax_mc.set_title("Monte Carlo Price Convergence")
ax_mc.legend()
st.pyplot(fig_mc)

st.divider()
st.subheader("Option Payoff Diagram")
S_range = np.linspace(S * 0.5, S * 1.5, 100)
if option_type == "Call":
    payoffs = np.maximum(S_range - K, 0)
else:
    payoffs = np.maximum(K - S_range, 0)

fig, ax = plt.subplots()
ax.plot(S_range, payoffs)
ax.set_xlabel("Stock Price at Expiration")
ax.set_ylabel("Payoff ($)")
ax.set_title(f"{option_type} Option Payoff")
st.pyplot(fig)
