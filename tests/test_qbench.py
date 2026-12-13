import itertools

import numpy as np
import pytest

from qbench import sim
from qbench.bench import run_instance
from qbench.classical import brute_force, shots_to_99, simulated_annealing
from qbench.cli import main
from qbench.problems import make
from qbench.qaoa import QAOA, cost_scale, gate_counts, interp, to_ising
from qbench.qubo import QUBO, index_to_bits


# ---------------------------------------------------------------- simulator
def _random_state(n, seed=0):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    return psi / np.linalg.norm(psi)


def _full_matrix(U, q, n):
    """Textbook Kronecker product: qubit 0 is the rightmost factor."""
    ops = [np.eye(2)] * n
    ops[q] = U
    M = np.array([[1.0]])
    for op in reversed(ops):
        M = np.kron(M, op)
    return M


def test_single_qubit_gate_matches_kronecker_product():
    n, psi = 4, _random_state(4)
    for q in range(n):
        assert np.allclose(sim.apply_1q(psi, sim.H, q), _full_matrix(sim.H, q, n) @ psi)


def test_two_qubit_gate_cnot():
    # CNOT with control q0, target q1; basis |q1 q0>: 00, 01, 10, 11  (01 <-> 11)
    cnot = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
    psi = sim.zero_state(3)
    psi = sim.apply_1q(psi, sim.X, 0)            # |001>
    psi = sim.apply_2q(psi, cnot, 0, 1)          # -> |011>
    assert np.isclose(abs(psi[0b011]), 1.0)


def test_mixer_fast_path_equals_rx_on_every_qubit():
    n, beta = 5, 0.37
    psi = _random_state(n, 1)
    slow = psi.copy()
    for q in range(n):
        slow = sim.apply_1q(slow, sim.rx(2 * beta), q)
    assert np.allclose(sim.mixer(psi.copy(), beta, n), slow)


def test_evolution_is_unitary():
    n = 6
    psi = sim.plus_state(n)
    cost = np.random.default_rng(2).normal(size=1 << n)
    for g, b in [(0.3, 0.2), (1.1, 0.9)]:
        sim.phase(psi, g, cost)
        sim.mixer(psi, b, n)
    assert np.isclose(np.linalg.norm(psi), 1.0)


# ---------------------------------------------------------------- QUBO and encodings
def test_squared_penalty_expands_correctly():
    q = QUBO(3)
    q.add_squared({0: 1.0, 1: 2.0, 2: -1.0}, 1.0, 3.0)
    for k in range(8):
        x = index_to_bits(k, 3)
        assert np.isclose(q.energy(x), 3.0 * (x[0] + 2 * x[1] - x[2] - 1) ** 2)
    assert np.allclose(q.all_energies(), [q.energy(index_to_bits(k, 3)) for k in range(8)])


def test_ising_form_matches_qubo_and_scale_is_std():
    q = make("timetable", 4, 0).qubo()
    c, h, J = to_ising(q)
    E = q.all_energies()
    idx = np.arange(1 << q.n)
    Z = np.array([1 - 2 * ((idx >> i) & 1) for i in range(q.n)]).T
    assert np.allclose(E, c + Z @ h + np.einsum("ki,ij,kj->k", Z, J, Z))
    assert np.isclose(cost_scale(q), E.std())


def _true_optimum(p):
    if p.kind == "route":
        return min(p.tour_length(list(o)) for o in itertools.permutations(range(1, p.m + 1)))
    if p.kind == "timetable":
        return min(p.clashes(list(a)) for a in itertools.product(range(p.slots), repeat=p.n))
    combos = itertools.combinations(range(p.n), p.n // 2)
    return min(p.objective(np.isin(np.arange(p.n), c).astype(int)) for c in combos)


@pytest.mark.parametrize("kind,size", [("route", 3), ("route", 4), ("timetable", 4), ("timetable", 5), ("split", 10)])
def test_qubo_minimum_is_the_real_optimum(kind, size):
    """Penalties are big enough: the lowest-energy bitstring is valid and truly optimal."""
    for seed in range(4):
        p = make(kind, size, seed)
        x, _, _ = brute_force(p.qubo())
        assert p.feasible(x)
        assert np.isclose(p.objective(x), _true_optimum(p))


def test_route_round_trip():
    p = make("route", 4, 0)
    order = [3, 1, 4, 2]
    assert p.order(p.encode(order)) == order
    x = p.encode(order).copy()
    x[0] ^= 1
    assert not p.feasible(x)


# ---------------------------------------------------------------- solvers
def test_annealing_finds_the_optimum():
    p = make("timetable", 5, 1)
    q = p.qubo()
    _, e_opt, _ = brute_force(q)
    _, E, _ = simulated_annealing(q, runs=32, seed=0)
    assert np.isclose(E.min(), e_opt)


def test_qaoa_beats_random_and_improves_with_depth():
    p = make("timetable", 4, 0)
    q = p.qubo()
    E = q.all_energies()
    optimal = np.isclose(E, E.min())
    res = QAOA(q, "mean", energies=E).optimise_all(3)
    p_opt = [r.probs[optimal].sum() for r in res]
    assert p_opt[-1] > 5 * optimal.mean()
    assert p_opt[-1] >= p_opt[0]
    assert all(np.isclose(r.probs.sum(), 1.0) for r in res)


def test_cvar_objective_matches_definition():
    q = make("split", 6, 0).qubo()
    solver = QAOA(q, "cvar", alpha=0.25)
    params = [0.4, 0.3]
    probs = np.abs(solver.state([0.4], [0.3])) ** 2
    order = np.argsort(solver.cost)
    acc, total = 0.0, 0.0
    for k in order:
        take = min(probs[k], 0.25 - acc)
        if take <= 0:
            break
        total += take * solver.cost[k]
        acc += take
    assert np.isclose(solver.value(params), total / 0.25)


def test_interp_rule():
    assert np.allclose(interp(np.array([1.0])), [1.0, 1.0])
    assert np.allclose(interp(np.array([1.0, 3.0])), [1.0, 2.0, 3.0])


def test_shots_to_99():
    assert shots_to_99(0.5) == 7
    assert shots_to_99(0.0) == float("inf")
    assert shots_to_99(1.0) == 1


def test_gate_counts():
    q = make("split", 6, 0).qubo()
    g = gate_counts(q, 2)
    assert g["qubits"] == 6 and g["zz_terms"] == 15 and g["cnots"] == 60


# ---------------------------------------------------------------- end to end
def test_run_instance_end_to_end():
    r = run_instance(make("route", 3, 0), p_max=2)
    assert r["heuristic"]["gap"] < 1e-9
    assert r["annealing"]["gap"] < 1e-9
    assert max(q["p_opt"] for q in r["qaoa"]) > r["random"]["p_opt"]


def test_cli_solve(capsys):
    assert main(["solve", "split", "8", "--p", "1"]) == 0
    assert "QAOA" in capsys.readouterr().out


def test_summary_counts_exact_optimum_as_found():
    from qbench.bench import summarise
    r = run_instance(make("split", 8, 0), p_max=1)
    for q in r["qaoa"]:
        q["best_of_shots_gap"] = 0.0      # exactly optimal must count, not be treated as "missing"
    assert summarise([r])[0]["qaoa_found_opt"] == 1
