
import numpy as np
from scipy.stats import norm


def black_scholes(S, K, T, r, sigma, option_type="call"):
    """
    Calculate Black-Scholes European option price.

    S: Underlying asset price
    K: Strike price
    T: Time to maturity (years)
    r: Risk-free interest rate
    sigma: Volatility
    option_type: 'call' or 'put'
    """

    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive.")

    S = np.asarray(S, dtype=float)

    if np.any(S <= 0):
        raise ValueError("Asset price must be positive.")

    d1 = (
        np.log(S / K) +
        (r + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

    elif option_type == "put":
        price = K * np.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return price


def _d1_d2(S, K, T, r, sigma, q=0.0):
    d1 = (
        np.log(S / K) +
        (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    return d1, d2


def delta(S, K, T, r, sigma, q=0.0, option_type="call"):
    d1, _ = _d1_d2(S, K, T, r, sigma, q)

    if option_type == "call":
        return np.exp(-q*T) * norm.cdf(d1)

    elif option_type == "put":
        return np.exp(-q*T) * (norm.cdf(d1) - 1)

    raise ValueError("Invalid option type")


def gamma(S, K, T, r, sigma, q=0.0):
    d1, _ = _d1_d2(S, K, T, r, sigma, q)

    return (
        np.exp(-q*T) * norm.pdf(d1)
        / (S * sigma * np.sqrt(T))
    )


def vega(S, K, T, r, sigma, q=0.0):
    d1, _ = _d1_d2(S, K, T, r, sigma, q)

    return S * np.exp(-q*T) * norm.pdf(d1) * np.sqrt(T)


def theta(S, K, T, r, sigma, q=0.0, option_type="call"):
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)

    first_term = (
        -S * np.exp(-q*T) * norm.pdf(d1) * sigma
        / (2 * np.sqrt(T))
    )

    if option_type == "call":
        return (
            first_term
            - r * K * np.exp(-r*T) * norm.cdf(d2)
            + q * S * np.exp(-q*T) * norm.cdf(d1)
        )

    elif option_type == "put":
        return (
            first_term
            + r * K * np.exp(-r*T) * norm.cdf(-d2)
            - q * S * np.exp(-q*T) * norm.cdf(-d1)
        )

    raise ValueError("Invalid option type")
