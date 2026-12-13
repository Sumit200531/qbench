"""QAOA (Farhi, Goldstone, Gutmann 2014) on the statevector simulator.

    |psi(gamma, beta)> = prod_{l=1..p} exp(-i beta_l B) exp(-i gamma_l C) |+>^n

C is the problem's cost (the QUBO energy of each bitstring) and B = sum_i X_i.
A classical optimiser tunes the 2p angles to make low-cost bitstrings likely; then we
measure and keep the best valid answer we saw.

Two training objectives are supported:
  * "mean": the standard expected cost <C>
  * "cvar": the mean of the best alpha-fraction of outcomes (Barkoutsos et al. 2020),
            which cares only about the good tail and usually works better for constrained
            problems.

Angles for p layers are initialised from the p-1 solution with the INTERP rule
(Zhou et al. 2020), which avoids a random search in 2p dimensions.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from . import sim
from .qubo import QUBO


def to_ising(q: QUBO) -> tuple[float, np.ndarray, np.ndarray]:
    """Rewrite x_i = (1 - z_i) / 2 with z_i in {-1, +1}:  E = c + sum h_i z_i + sum J_ij z_i z_j."""
    d = np.diag(q.Q)
    U = np.triu(q.Q, 1)
    c = q.offset + d.sum() / 2 + U.sum() / 4
    h = -d / 2 - (U.sum(1) + U.sum(0)) / 4
    J = U / 4
    return float(c), h, J


def cost_scale(q: QUBO) -> float:
    """Standard deviation of the energy over uniformly random bitstrings, from the Ising form.

    Computed from the coefficients alone (no enumeration), so it is a fair normalisation
    that a real quantum run could also use."""
    _, h, J = to_ising(q)
    return float(np.sqrt((h ** 2).sum() + (J ** 2).sum())) or 1.0


def gate_counts(q: QUBO, p: int) -> dict:
    """Gates in the textbook QAOA circuit before any compilation for real hardware.

    Each z_i z_j term becomes CNOT-RZ-CNOT, each z_i term an RZ, and the mixer is one RX per qubit."""
    _, h, J = to_ising(q)
    zz = int(np.count_nonzero(J))
    z = int(np.count_nonzero(np.abs(h) > 1e-12))
    return {
        "qubits": q.n,
        "zz_terms": zz,
        "cnots": 2 * zz * p,
        "single_qubit": q.n + (z + zz + q.n) * p,   # H layer, then RZ, RZ (inside ZZ), RX per layer
    }


@dataclass
class QAOAResult:
    p: int
    objective: str
    gammas: np.ndarray
    betas: np.ndarray
    value: float              # final training objective (normalised units)
    probs: np.ndarray         # probability of each bitstring
    evaluations: int
    seconds: float

    @property
    def angles(self) -> list[float]:
        return list(self.gammas) + list(self.betas)


class QAOA:
    def __init__(self, q: QUBO, objective: str = "mean", alpha: float = 0.1, energies: np.ndarray | None = None):
        if objective not in ("mean", "cvar"):
            raise ValueError("objective must be 'mean' or 'cvar'")
        self.q, self.n = q, q.n
        self.objective, self.alpha = objective, alpha
        E = q.all_energies() if energies is None else energies
        self.energies = E
        self.scale = cost_scale(q)
        self.cost = (E - E.mean()) / self.scale   # shifting by a constant only changes a global phase
        self._order = np.argsort(self.cost)
        self.evaluations = 0

    def state(self, gammas, betas) -> np.ndarray:
        psi = sim.plus_state(self.n)
        for g, b in zip(gammas, betas):
            sim.phase(psi, g, self.cost)
            sim.mixer(psi, b, self.n)
        return psi

    def value(self, params) -> float:
        self.evaluations += 1
        p = len(params) // 2
        probs = np.abs(self.state(params[:p], params[p:])) ** 2
        if self.objective == "mean":
            return float(probs @ self.cost)
        # CVaR: average cost over the lowest-cost alpha share of probability mass
        ps, cs = probs[self._order], self.cost[self._order]
        cum = np.cumsum(ps)
        take = np.clip(self.alpha - (cum - ps), 0.0, ps)
        return float(take @ cs / self.alpha)

    def _refine(self, x0) -> tuple[np.ndarray, float]:
        r = minimize(self.value, x0, method="Nelder-Mead",
                     options={"maxiter": 250 * len(x0), "xatol": 1e-4, "fatol": 1e-6})
        return r.x, float(r.fun)

    def optimise(self, p: int) -> QAOAResult:
        """Train p = 1, 2, ... in turn (INTERP warm start) and return the depth-p result."""
        return self.optimise_all(p)[-1]

    def optimise_all(self, p_max: int) -> list[QAOAResult]:
        t0, self.evaluations, results = time.perf_counter(), 0, []
        # depth 1: coarse grid, then local refinement
        best = None
        for g in np.linspace(0.05, np.pi, 24):
            for b in np.linspace(0.05, np.pi / 2, 12):
                v = self.value([g, b])
                if best is None or v < best[1]:
                    best = ([g, b], v)
        x, v = self._refine(np.array(best[0]))
        results.append(self._result(x, v, 1, t0))
        for p in range(2, p_max + 1):
            g, b = x[:p - 1], x[p - 1:]
            x0 = np.concatenate([interp(g), interp(b)])
            x, v = self._refine(x0)
            results.append(self._result(x, v, p, t0))
        return results

    def _result(self, x, v, p, t0) -> QAOAResult:
        probs = sim.probabilities(self.state(x[:p], x[p:]))
        return QAOAResult(p, self.objective, x[:p].copy(), x[p:].copy(), v, probs,
                          self.evaluations, time.perf_counter() - t0)

    def landscape(self, steps: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Depth-1 training objective on a (gamma, beta) grid, for the report heat map."""
        gs = np.linspace(0, np.pi, steps)
        bs = np.linspace(0, np.pi / 2, steps // 2)
        Z = np.array([[self.value([g, b]) for g in gs] for b in bs])
        return gs, bs, Z


def interp(a: np.ndarray) -> np.ndarray:
    """INTERP: stretch p angles onto p+1 points by linear interpolation."""
    p = len(a)
    out = np.zeros(p + 1)
    for i in range(p + 1):  # i is 0-based; the paper's formula uses 1-based indices
        left = a[i - 1] if i >= 1 else 0.0
        right = a[i] if i < p else 0.0
        out[i] = (i / p) * left + ((p - i) / p) * right
    return out
