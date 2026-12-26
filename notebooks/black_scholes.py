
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



def price(S, K, T, r, sigma, q=0.0, option_type="call"):
    """
    Black-Scholes European option price.

    S: Underlying asset price
    K: Strike price
    T: Time to maturity
    r: Risk-free interest rate
    sigma: Volatility
    q: Continuous dividend yield
    option_type: 'call' or 'put'
    """

    S = np.asarray(S, dtype=float)

    if K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("K, T and sigma must be positive.")

    if np.any(S <= 0):
        raise ValueError("S must be positive.")

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)

    if option_type == "call":

        return (
            S * np.exp(-q*T) * norm.cdf(d1)
            - K * np.exp(-r*T) * norm.cdf(d2)
        )

    elif option_type == "put":

        return (
            K * np.exp(-r*T) * norm.cdf(-d2)
            - S * np.exp(-q*T) * norm.cdf(-d1)
        )

    else:
        raise ValueError("Invalid option type")

def crr_price(S, K, T, r, sigma, N=100,
              option_type="call", q=0.0, american=False):
    """
    Cox-Ross-Rubinstein (CRR) binomial option pricing model.

    Supports both European and American options.
    """

    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive.")

    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive.")

    if not isinstance(N, int) or isinstance(N, bool) or N < 1:
        raise ValueError("N must be a positive integer.")

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    if not isinstance(american, bool):
        raise ValueError("american must be True or False.")

    # Time step
    dt = T / N

    # Up and down factors
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u

    # Risk-neutral probability
    p = (np.exp((r - q) * dt) - d) / (u - d)

    if not 0 <= p <= 1:
        raise ValueError("Invalid risk-neutral probability.")

    # Discount factor
    discount = np.exp(-r * dt)

    # Stock prices at maturity
    j = np.arange(N + 1)

    ST = S * (u ** j) * (d ** (N - j))

    # Payoff at maturity
    if option_type == "call":
        option_values = np.maximum(ST - K, 0)
    else:
        option_values = np.maximum(K - ST, 0)

    # Backward induction
    for i in range(N - 1, -1, -1):

        # Continuation value
        option_values = discount * (
            p * option_values[1:]
            + (1 - p) * option_values[:-1]
        )

        # Early exercise condition (American options)
        if american:

            j = np.arange(i + 1)

            stock_prices = S * (u ** j) * (d ** (i - j))

            if option_type == "call":
                exercise_value = np.maximum(stock_prices - K, 0)

            else:
                exercise_value = np.maximum(K - stock_prices, 0)

            # Choose the better of exercise and continuation
            option_values = np.maximum(
                option_values,
                exercise_value
            )
    return float(option_values[0])


def mc_price(S, K, T, r, sigma, N=10000,
             option_type="call", q=0.0, seed=None,
             antithetic=False, control_variate=False):
    """
    Monte Carlo European option pricing under Black-Scholes.

    Supports:
    - Standard Monte Carlo
    - Antithetic variates
    - Control variates using the stock price
    - Both variance reduction techniques
    """

    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive.")
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive.")
    if not isinstance(N, int) or isinstance(N, bool) or N < 2:
        raise ValueError("N must be an integer >= 2.")
    if option_type not in ("call", "put"):
        raise ValueError("Invalid option type.")

    rng = np.random.default_rng(seed)

    # Generate random numbers
    if antithetic:
        n = (N + 1) // 2
        Z = rng.standard_normal(n)
        Z = np.concatenate([Z, -Z])[:N]
    else:
        Z = rng.standard_normal(N)

    # Simulate terminal stock prices
    ST = S * np.exp(
        (r - q - 0.5 * sigma**2) * T
        + sigma * np.sqrt(T) * Z
    )

    # Option payoffs
    if option_type == "call":
        payoff = np.maximum(ST - K, 0)
    else:
        payoff = np.maximum(K - ST, 0)

    discount = np.exp(-r * T)

    # Standard Monte Carlo
    if not control_variate:
        discounted_payoff = discount * payoff
        return (
            np.mean(discounted_payoff),
            np.std(discounted_payoff, ddof=1) / np.sqrt(N)
        )

    # Control variate: discounted stock price
    X = discount * ST
    Y = discount * payoff

    # Known theoretical expectation of X
    EX = S * np.exp(-q * T)

    # Estimate optimal control coefficient
    beta = np.cov(Y, X, ddof=1)[0, 1] / np.var(X, ddof=1)

    # Adjusted payoffs
    adjusted_payoff = Y - beta * (X - EX)

    price = np.mean(adjusted_payoff)
    se = np.std(adjusted_payoff, ddof=1) / np.sqrt(N)

    return price, se

def asian_arithmetic_price(S, K, T, r, sigma, N=10000,
                           option_type="call", q=0.0, seed=None):
    """ Monte Carlo pricing for Asian options with arithmetic averaging.
    under the Black-Scholes framework.
    """
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive.")
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive.")
    if not isinstance(N, int) or isinstance(N, bool) or N < 1:
        raise ValueError("N must be a positive integer.")
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")
    if seed is not None:
        np.random.seed(seed)
    # Simulate stock price paths
    dt = T / N
    Z = np.random.standard_normal((N, N))
    S_paths = np.zeros_like(Z)
    S_paths[0] = S
    for t in range(1, N):
        S_paths[t] = S_paths[t - 1] * np.exp(
            (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z[t]
        )
    # Calculate arithmetic average of stock prices
    A = np.mean(S_paths, axis=0)
    # Calculate option payoffs based on average price
    if option_type == "call":
        payoffs = np.maximum(A - K, 0)
    else:
        payoffs = np.maximum(K - A, 0)
    # Discount payoffs back to present value
    price = np.exp(-r * T) * np.mean(payoffs)
    return price
