"""QUBO: quadratic unconstrained binary optimization.

Every problem in qbench is turned into the same shape:

    minimise  E(x) = offset + sum_i Q[i,i] x_i + sum_{i<j} Q[i,j] x_i x_j,   x_i in {0, 1}

This is the format quantum optimisers (QAOA, annealers) accept, so it is also
the format the classical baselines solve, to keep the comparison fair.

Bit order: in a basis-state index k, variable i is (k >> i) & 1.
"""
from __future__ import annotations

import numpy as np


class QUBO:
    def __init__(self, n: int, labels: list[str] | None = None):
        self.n = n
        self.Q = np.zeros((n, n))  # upper triangular, diagonal = linear terms
        self.offset = 0.0
        self.labels = labels or [f"x{i}" for i in range(n)]

    # ---- building -------------------------------------------------------
    def add_linear(self, i: int, w: float) -> None:
        self.Q[i, i] += w

    def add_quadratic(self, i: int, j: int, w: float) -> None:
        if i == j:  # x_i * x_i == x_i for binary variables
            self.Q[i, i] += w
            return
        if i > j:
            i, j = j, i
        self.Q[i, j] += w

    def add_constant(self, c: float) -> None:
        self.offset += c

    def add_squared(self, terms: dict[int, float], target: float, weight: float) -> None:
        """Add weight * (sum_i a_i x_i - target)^2. Used for 'exactly one' style constraints."""
        items = list(terms.items())
        self.add_constant(weight * target * target)
        for idx, (i, a) in enumerate(items):
            # a^2 x^2 = a^2 x, and the cross term with -target
            self.add_linear(i, weight * (a * a - 2 * target * a))
            for j, b in items[idx + 1:]:
                self.add_quadratic(i, j, 2 * weight * a * b)

    # ---- evaluating -----------------------------------------------------
    def energy(self, x) -> float:
        x = np.asarray(x, dtype=float)
        return float(self.offset + x @ np.triu(self.Q) @ x)

    def symmetric(self) -> np.ndarray:
        """Q as a symmetric matrix with linear terms on the diagonal (handy for local search)."""
        S = np.triu(self.Q, 1)
        return S + S.T + np.diag(np.diag(self.Q))

    def all_energies(self) -> np.ndarray:
        """Energy of every one of the 2^n bitstrings. Only sensible for n <= ~24."""
        if self.n > 26:
            raise ValueError(f"{self.n} variables is too many to enumerate")
        N = 1 << self.n
        idx = np.arange(N, dtype=np.int64)
        bits = [((idx >> i) & 1).astype(np.float64) for i in range(self.n)]
        E = np.full(N, self.offset)
        for i in range(self.n):
            if self.Q[i, i] != 0.0:
                E += self.Q[i, i] * bits[i]
            for j in range(i + 1, self.n):
                if self.Q[i, j] != 0.0:
                    E += self.Q[i, j] * (bits[i] * bits[j])
        return E

    @property
    def num_quadratic(self) -> int:
        return int(np.count_nonzero(np.triu(self.Q, 1)))


def index_to_bits(k: int, n: int) -> np.ndarray:
    return np.array([(k >> i) & 1 for i in range(n)], dtype=np.int8)


def bits_to_index(x) -> int:
    return int(sum(int(b) << i for i, b in enumerate(x)))
