"""Semi-Markov likelihood of on/off samples at arbitrary times.

The event durations are a mixture of Erlang distributions and the pauses a
mixture of exponential distributions. The stages of all components are the
hidden states of a Markov chain, whose samples only reveal on or off. An EM
algorithm adjusts the weights of the mixtures. The expected number of events
of each component follows from the derivative of the log-likelihood with
respect to the rates of the chain.
"""
import numba as nb
import numpy as np

COMPONENTS, STAGES, PAUSES = 13, 4, 9
DURATIONS = np.exp(np.linspace(np.log(0.02), np.log(25.0), COMPONENTS))
PAUSE_MEANS = np.exp(np.linspace(np.log(0.05), np.log(4000.0), PAUSES))
ON = COMPONENTS * STAGES                     # hidden states of the events
STATES = ON + PAUSES
QUANTILES = np.linspace(0.03, 0.97, 24)

# Intervals are rounded to SHORTEST * 2 ** (i / STEPS). The matrix exponentials
# start HALVINGS halvings below SHORTEST and are squared LEVELS - 1 times.
SHORTEST, STEPS, HALVINGS, LEVELS = 0.02, 6, 4, 14
LONG_LEVELS = 21                             # for the full length of long gaps


def prepare(t, b, levels=LEVELS):
    """Readings and rounded intervals of a sequence of samples."""
    interval = np.maximum(np.diff(t), 1e-9)
    index = np.rint(np.log2(interval / SHORTEST) * STEPS)
    index = np.clip(index, 0, STEPS * (levels - HALVINGS) - 1)
    return np.asarray(b).astype(np.int64), index.astype(np.int64)


def generator(w, v):
    """Rates between the hidden states for the weights w (events), v (pauses)."""
    Q = np.zeros((STATES, STATES))
    r, s = STAGES / DURATIONS, 1 / PAUSE_MEANS
    for m in range(COMPONENTS):
        for k in range(STAGES):
            a = m * STAGES + k
            Q[a, a] = -r[m]
            if k + 1 < STAGES:
                Q[a, a + 1] = r[m]
            else:
                Q[a, ON:] = r[m] * v
    for j in range(PAUSES):
        Q[ON + j, ON + j] = -s[j]
        Q[ON + j, 0:ON:STAGES] = s[j] * w
    return Q


def stationary(w, v):
    on, off = np.repeat(w * DURATIONS / STAGES, STAGES), v * PAUSE_MEANS
    return np.r_[on, off] / (on.sum() + off.sum())


def transitions(Q, levels=LEVELS):
    """Matrix exponentials of Q for all rounded intervals."""
    h = SHORTEST * 2.0 ** (np.arange(STEPS) / STEPS) / 2.0**HALVINGS
    A = Q[None] * h[:, None, None]
    terms = [np.broadcast_to(np.eye(STATES), A.shape)]
    for n in range(1, 7):                    # Taylor series of sixth order
        terms.append(terms[-1] @ A / n)
    P = np.zeros((levels, STEPS, STATES, STATES))
    P[0] = sum(terms)
    for level in range(1, levels):
        P[level] = P[level - 1] @ P[level - 1]
    return P, A, h


def transitions_adjoint(P, A, h, D):
    """Derivative with respect to Q from the derivative D with respect to P."""
    X = D.copy()
    for level in range(len(P) - 1, 0, -1):
        Pt = P[level - 1].transpose(0, 2, 1)
        X[level - 1] += X[level] @ Pt + Pt @ X[level]
    At, G = A.transpose(0, 2, 1), np.zeros_like(A)
    terms = [np.broadcast_to(np.eye(STATES), A.shape)]
    for n in range(1, 7):
        terms.append(terms[-1] @ A / n)
    bar = X[0].copy()
    for n in range(6, 0, -1):
        G += terms[n - 1].transpose(0, 2, 1) @ bar / n
        bar = X[0] + bar @ At / n
    return (G * h[:, None, None]).sum(0)


@nb.njit(cache=True, fastmath=True)
def _forward_backward(P, pi, b, g, on, steps, halvings, derivative):
    """Log-likelihood and its derivative with respect to P for exact readings."""
    n, N = len(b), len(pi)
    alpha, c = np.zeros((n, N)), np.zeros(n)
    lo, hi, z = (0 if b[0] else on), (on if b[0] else N), 0.0
    for a in range(lo, hi):
        alpha[0, a] = pi[a]
        z += pi[a]
    c[0] = z
    for a in range(lo, hi):
        alpha[0, a] /= z
    ll = np.log(z)
    for i in range(1, n):
        p = P[g[i - 1] // steps + halvings, g[i - 1] % steps]
        lo2, hi2, z = (0 if b[i] else on), (on if b[i] else N), 0.0
        for x in range(lo, hi):
            q = alpha[i - 1, x]
            for y in range(lo2, hi2):
                alpha[i, y] += q * p[x, y]
        for y in range(lo2, hi2):
            z += alpha[i, y]
        z = max(z, 1e-280)
        c[i] = z
        for y in range(lo2, hi2):
            alpha[i, y] /= z
        ll += np.log(z)
        lo, hi = lo2, hi2
    D = np.zeros_like(P)
    if derivative:
        beta, new = np.ones(N), np.zeros(N)
        for i in range(n - 1, 0, -1):
            level, step = g[i - 1] // steps + halvings, g[i - 1] % steps
            p, d = P[level, step], D[level, step]
            lo2, hi2 = (0 if b[i] else on), (on if b[i] else N)
            lo1, hi1 = (0 if b[i - 1] else on), (on if b[i - 1] else N)
            for x in range(lo1, hi1):
                a, r = alpha[i - 1, x] / c[i], 0.0
                for y in range(lo2, hi2):
                    d[x, y] += a * beta[y]
                    r += p[x, y] * beta[y]
                new[x] = r / c[i]
            for x in range(lo1, hi1):
                beta[x] = new[x]
    return ll, D


@nb.njit(cache=True, fastmath=True)
def _forward_backward_errors(P, pi, b, g, error_rate, on, steps, halvings):
    """The same if each reading is wrong with the probability error_rate."""
    n, N = len(b), len(pi)
    alpha, c, e = np.zeros((n, N)), np.zeros(n), np.zeros((2, N))
    for a in range(N):
        e[1, a] = 1 - error_rate if a < on else error_rate
        e[0, a] = error_rate if a < on else 1 - error_rate
    z = 0.0
    for a in range(N):
        alpha[0, a] = pi[a] * e[b[0], a]
        z += alpha[0, a]
    c[0] = z
    alpha[0] /= z
    ll = np.log(z)
    for i in range(1, n):
        p, z = P[g[i - 1] // steps + halvings, g[i - 1] % steps], 0.0
        for x in range(N):
            q = alpha[i - 1, x]
            if q < 1e-14:
                continue
            for y in range(N):
                alpha[i, y] += q * p[x, y]
        for y in range(N):
            alpha[i, y] *= e[b[i], y]
            z += alpha[i, y]
        c[i] = z
        alpha[i] /= z
        ll += np.log(z)
    D = np.zeros_like(P)
    beta, new, w = np.ones(N), np.zeros(N), np.zeros(N)
    for i in range(n - 1, 0, -1):
        level, step = g[i - 1] // steps + halvings, g[i - 1] % steps
        p = P[level, step]
        for y in range(N):
            w[y] = e[b[i], y] * beta[y] / c[i]
        for x in range(N):
            a, r = alpha[i - 1, x], 0.0
            for y in range(N):
                D[level, step, x, y] += a * w[y]
                r += p[x, y] * w[y]
            new[x] = r
        beta[:] = new
    return ll, D


def log_likelihood(record, w, v, levels=LEVELS):
    b, g = record
    P, _, _ = transitions(generator(w, v), levels)
    return _forward_backward(P, stationary(w, v), b, g, ON, STEPS, HALVINGS, False)[0]


def em_update(record, w, v, prior_on, prior_off, error_rate=0.0, levels=LEVELS):
    """One EM update. Returns the new weights, the expected numbers of events and
    pauses of each component, and the log-likelihood of the old weights."""
    b, g = record
    P, A, h = transitions(generator(w, v), levels)
    pi = stationary(w, v)
    if error_rate:
        ll, D = _forward_backward_errors(P, pi, b, g, error_rate, ON, STEPS, HALVINGS)
    else:
        ll, D = _forward_backward(P, pi, b, g, ON, STEPS, HALVINGS, True)
    G = transitions_adjoint(P, A, h, D)
    s, r = 1 / PAUSE_MEANS, STAGES / DURATIONS
    n_on = np.maximum(w * (s[:, None] * G[ON:, 0:ON:STAGES]).sum(0), 0)
    n_off = np.maximum(v * (r[:, None] * G[STAGES - 1:ON:STAGES, ON:]).sum(0), 0)
    w = (n_on + prior_on) / (n_on + prior_on).sum()
    v = (n_off + prior_off) / (n_off + prior_off).sum()
    return w, v, n_on, n_off, ll


def em(record, prior_on, prior_off, start=None, iterations=30, tolerance=1e-5,
       error_rate=0.0, levels=LEVELS):
    """Maximize the likelihood with the pseudo-counts prior_on and prior_off.

    Unless start = (w, v) is given, the updates start from the normalized
    pseudo-counts. The arguments and results are those of em_update.
    """
    w, v = start or (prior_on / prior_on.sum(), prior_off / prior_off.sum())
    old = -np.inf
    for n in range(iterations):
        w, v, n_on, n_off, ll = em_update(record, w, v, prior_on, prior_off,
                                          error_rate, levels)
        if ll - old < tolerance * abs(ll) and n > 3:
            break
        old = ll
    return w, v, n_on, n_off, ll


def erlang_cdf(u, mean):
    x = STAGES * u[:, None] / mean[None]
    total, term = np.ones_like(x), np.ones_like(x)
    for n in range(1, STAGES):
        term = term * x / n
        total = total + term
    return 1 - np.exp(-x) * total


_GRID = np.exp(np.linspace(np.log(0.001), np.log(400.0), 600))
_CDF = erlang_cdf(_GRID, DURATIONS)


def duration_quantiles(w):
    """Log quantiles of the event duration for the weights w."""
    return np.interp(QUANTILES, _CDF @ w, np.log(_GRID))


def log_mean(w):
    return float(np.log((w * DURATIONS).sum()))


def log_rate(w, v):
    return float(-np.log((w * DURATIONS).sum() + (v * PAUSE_MEANS).sum()))
