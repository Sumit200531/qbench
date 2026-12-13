"""Classical baselines that solve the *same* QUBO the quantum circuit sees.

* brute_force          - try every bitstring (ground truth; exponential)
* simulated_annealing  - the standard classical rival to quantum optimisation
* the problem's own heuristic lives on each Problem class (problems.py)
"""
from __future__ import annotations

import time

import numpy as np

from .qubo import QUBO, index_to_bits


def brute_force(q: QUBO, energies: np.ndarray | None = None) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    E = q.all_energies() if energies is None else energies
    k = int(np.argmin(E))
    return index_to_bits(k, q.n), float(E[k]), time.perf_counter() - t0


def simulated_annealing(q: QUBO, runs: int = 64, sweeps: int = 300, seed: int = 0,
                        t_hot: float | None = None, t_cold: float | None = None):
    """Annealing on the QUBO, `runs` independent chains advanced together with numpy.

    Each step tries a single bit flip, then a swap (flip one 0 and one 1 together). The swap
    move matters: constraints like "exactly half the orders per rider" sit behind a penalty
    wall that single flips must climb, which would make the classical side look worse than
    it really is.

    Returns (final bitstrings of shape (runs, n), their energies, seconds taken).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = q.n
    S = q.symmetric()
    lin = np.diag(S).copy()
    off = S - np.diag(lin)
    x = rng.integers(0, 2, size=(runs, n)).astype(float)
    field = x @ off                       # field[r, i] = sum_j off[i, j] x[r, j]
    scale = np.abs(S).sum(1).max() or 1.0
    t_hot = t_hot if t_hot is not None else 0.3 * scale
    t_cold = t_cold if t_cold is not None else 1e-3 * scale
    temps = np.geomspace(t_hot, t_cold, sweeps)
    rows = np.arange(runs)

    def accept(delta, T):
        return (delta <= 0) | (rng.random(runs) < np.exp(-np.maximum(delta, 0) / T))

    for T in temps:
        for i in range(n):
            # single flip of bit i: +(lin_i + field_i) for 0->1, minus that for 1->0
            s_i = 1 - 2 * x[:, i]
            step = np.where(accept(s_i * (lin[i] + field[:, i]), T), s_i, 0.0)
            x[rows, i] += step
            field += step[:, None] * off[i][None, :]
            # swap: flip bit i together with a random bit j holding the opposite value
            j = rng.integers(0, n, size=runs)
            s_i, s_j = 1 - 2 * x[:, i], 1 - 2 * x[rows, j]
            ok = (s_i != s_j) & (j != i)
            delta = (s_i * (lin[i] + field[:, i]) + s_j * (lin[j] + field[rows, j])
                     + s_i * s_j * off[i, j])
            take = ok & accept(delta, T)
            si, sj = np.where(take, s_i, 0.0), np.where(take, s_j, 0.0)
            x[rows, i] += si
            x[rows, j] += sj
            field += si[:, None] * off[i][None, :] + sj[:, None] * off[j]
    energies = np.array([q.energy(r) for r in x])
    return x.astype(np.int8), energies, time.perf_counter() - t0


def shots_to_99(p: float) -> float:
    """How many independent tries until a success probability p gives a 99% chance of
    seeing the optimum at least once. inf if p == 0."""
    if p <= 0:
        return float("inf")
    if p >= 0.99:
        return 1.0
    return float(np.ceil(np.log(0.01) / np.log(1 - p)))
