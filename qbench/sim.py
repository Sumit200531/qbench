"""A small statevector simulator, written for QAOA.

A state of n qubits is a vector of 2^n complex amplitudes. Basis index k encodes the
bitstring with qubit i = (k >> i) & 1, the same order the QUBO uses.

QAOA only needs three operations, so that is all this file implements:

* uniform superposition |+>^n                 (Hadamard on every qubit)
* phase separator  exp(-i * gamma * C)        C is diagonal, so this is element-wise
* mixer            exp(-i * beta * X) on each qubit, i.e. RX(2*beta)

The general gate functions (apply_1q, apply_2q) exist so the tests can check the fast
paths against textbook matrices.
"""
from __future__ import annotations

import numpy as np

H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)


def rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def zero_state(n: int) -> np.ndarray:
    psi = np.zeros(1 << n, dtype=complex)
    psi[0] = 1.0
    return psi


def plus_state(n: int) -> np.ndarray:
    return np.full(1 << n, 1 / np.sqrt(1 << n), dtype=complex)


def apply_1q(psi: np.ndarray, U: np.ndarray, q: int) -> np.ndarray:
    """Apply a 2x2 gate U to qubit q."""
    v = psi.reshape(-1, 2, 1 << q)  # middle axis is qubit q
    return np.einsum("ab,ibj->iaj", U, v).reshape(-1)


def apply_2q(psi: np.ndarray, U: np.ndarray, q0: int, q1: int) -> np.ndarray:
    """Apply a 4x4 gate U to qubits (q0, q1); U's basis order is |q1 q0> = 00, 01, 10, 11."""
    n = psi.size.bit_length() - 1
    t = psi.reshape([2] * n)               # axis a corresponds to qubit n-1-a
    a0, a1 = n - 1 - q0, n - 1 - q1
    t = np.moveaxis(t, (a1, a0), (0, 1))   # bring (q1, q0) to the front
    shp = t.shape
    t = (U @ t.reshape(4, -1)).reshape(shp)
    return np.moveaxis(t, (0, 1), (a1, a0)).reshape(-1)


def mixer(psi: np.ndarray, beta: float, n: int) -> np.ndarray:
    """exp(-i beta X) on every qubit (= RX(2 beta)). Fast path, no matrices built."""
    c, s = np.cos(beta), -1j * np.sin(beta)
    for q in range(n):
        v = psi.reshape(-1, 2, 1 << q)
        a, b = v[:, 0, :].copy(), v[:, 1, :]
        v[:, 0, :] = c * a + s * b
        v[:, 1, :] = s * a + c * b
    return psi


def phase(psi: np.ndarray, gamma: float, cost: np.ndarray) -> np.ndarray:
    psi *= np.exp(-1j * gamma * cost)
    return psi


def probabilities(psi: np.ndarray) -> np.ndarray:
    p = np.abs(psi) ** 2
    return p / p.sum()


def sample(psi: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    """Measure `shots` times; returns the measured basis indices."""
    return rng.choice(psi.size, size=shots, p=probabilities(psi))
