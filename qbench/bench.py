"""Run quantum and classical solvers on the same instances and measure them the same way.

The fairness rules:
  * every solver gets the identical QUBO (same penalties, same scaling)
  * quality is judged by the real objective (km, clashing students), not QUBO energy
  * the ground truth is exact (brute force), so "optimal" means provably optimal
  * the quantum side is simulated without noise, which is its best possible case
  * success is reported as the number of tries needed for a 99% chance of seeing the
    optimum: shots for QAOA and random guessing, annealing runs for the classical solver
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import problems as P
from .classical import brute_force, shots_to_99, simulated_annealing
from .qaoa import QAOA, gate_counts
from .qubo import index_to_bits

SUITES = {
    # (kind, size): used by CI so it stays well under a minute
    "quick": {"instances": [("route", 3), ("timetable", 4), ("split", 8), ("split", 12)],
              "seeds": 2, "p_max": 2},
    "standard": {"instances": [("route", 3), ("route", 4), ("timetable", 4), ("timetable", 5),
                               ("split", 8), ("split", 12), ("split", 16)],
                 "seeds": 3, "p_max": 3},
}


def _gap(value, opt):
    if value is None:
        return None
    return float(value - opt) / opt * 100 if opt > 1e-9 else float(value - opt)


def run_instance(problem: P.Problem, seed: int = 0, p_max: int = 3, shots: int = 1000,
                 objectives=("mean", "cvar"), log=None, keep_state: bool = False) -> dict:
    """Solve one instance every way and measure it. With keep_state=True the result also
    carries (under '_state') the arrays the HTML report draws from; it is not JSON-safe."""
    q = problem.qubo()
    E = q.all_energies()
    N = E.size
    x_opt, e_opt, bf_s = brute_force(q, E)
    opt = problem.objective(x_opt)
    optimal = np.isclose(E, e_opt, rtol=0, atol=1e-6)
    # which bitstrings are valid solutions at all
    idx = np.arange(N)
    bits = ((idx[:, None] >> np.arange(q.n)) & 1).astype(np.int8)
    feasible = np.fromiter((problem.feasible(b) for b in bits), bool, count=N)

    out = {
        "kind": problem.kind, "name": problem.name, "unit": problem.unit, "seed": seed,
        "qubits": q.n, "optimum": opt, "optimal_solution": problem.describe(x_opt),
        "brute_force_seconds": bf_s,
        "random": {"p_opt": float(optimal.mean()), "p_feasible": float(feasible.mean()),
                   "shots99": shots_to_99(float(optimal.mean()))},
    }

    t0 = time.perf_counter()
    xh = problem.heuristic()
    out["heuristic"] = {"objective": problem.objective(xh), "seconds": time.perf_counter() - t0,
                        "solution": problem.describe(xh)}
    out["heuristic"]["gap"] = _gap(out["heuristic"]["objective"], opt)

    X, EA, sa_s = simulated_annealing(q, runs=64, seed=seed)
    succ = float(np.isclose(EA, e_opt, rtol=0, atol=1e-6).mean())
    best = X[int(np.argmin(EA))]
    sa_obj = problem.score(best)
    out["annealing"] = {"objective": sa_obj, "gap": _gap(sa_obj, opt), "runs": 64,
                        "success_per_run": succ, "seconds": sa_s,
                        "runs99": shots_to_99(succ),
                        "seconds99": sa_s / 64 * shots_to_99(succ)}

    rng = np.random.default_rng(seed)
    out["qaoa"] = []
    best_state = None
    for obj in objectives:
        solver = QAOA(q, obj, energies=E)
        for r in solver.optimise_all(p_max):
            samples = rng.choice(N, size=shots, p=r.probs)
            good = [k for k in samples if feasible[k]]
            best_k = min(good, key=lambda k: problem.objective(bits[k])) if good else None
            best_shot = problem.objective(bits[best_k]) if good else None
            p_opt = float(r.probs[optimal].sum())
            if keep_state and (best_state is None or p_opt > best_state["p_opt"]):
                best_state = {"p_opt": p_opt, "probs": r.probs,
                              "best_bits": None if best_k is None else bits[best_k]}
            out["qaoa"].append({
                "objective": obj, "p": r.p, "p_opt": p_opt,
                "p_feasible": float(r.probs[feasible].sum()),
                "shots99": shots_to_99(p_opt),
                "advantage_over_random": p_opt / out["random"]["p_opt"],
                "best_of_shots": best_shot, "best_of_shots_gap": _gap(best_shot, opt),
                "shots": shots, "evaluations": r.evaluations, "train_seconds": r.seconds,
                "angles": [round(a, 4) for a in r.angles],
                "gates": gate_counts(q, r.p),
            })
        if log:
            last = out["qaoa"][-1]
            log(f"  {problem.name:<38} {q.n:>2}q  QAOA-{obj:<4} p={last['p']}  "
                f"P(opt)={last['p_opt']:.3f}  ({last['advantage_over_random']:.0f}x random)")
    if keep_state:
        best_state.update(optimal=optimal, feasible=feasible, x_opt=x_opt)
        out["_state"] = best_state
    return out


def run_suite(name: str = "standard", log=print) -> dict:
    suite = SUITES[name]
    t0 = time.perf_counter()
    results = []
    for kind, size in suite["instances"]:
        for seed in range(suite["seeds"]):
            results.append(run_instance(P.make(kind, size, seed), seed=seed,
                                        p_max=suite["p_max"], log=log))
    return {"suite": name, "seconds": time.perf_counter() - t0, "results": results,
            "summary": summarise(results), "scaling": scaling_table()}


def _hit(gap) -> bool:
    """True when a method returned a provably optimal answer (gap is None if it found nothing valid)."""
    return gap is not None and gap < 1e-6


def summarise(results: list[dict]) -> list[dict]:
    """One row per (problem, size): medians across seeds."""
    rows = []
    groups = {}
    for r in results:
        groups.setdefault((r["kind"], r["name"]), []).append(r)
    for (kind, name), rs in groups.items():
        p_max = max(x["p"] for x in rs[0]["qaoa"])

        def med(f):
            v = [f(r) for r in rs]
            v = [x for x in v if x is not None]
            return float(np.median(v)) if v else None

        def qa(r, obj):
            return next(x for x in r["qaoa"] if x["objective"] == obj and x["p"] == p_max)

        rows.append({
            "kind": kind, "name": name, "qubits": rs[0]["qubits"], "instances": len(rs), "p": p_max,
            "random_p_opt": med(lambda r: r["random"]["p_opt"]),
            "qaoa_p_opt": med(lambda r: qa(r, "mean")["p_opt"]),
            "qaoa_cvar_p_opt": med(lambda r: qa(r, "cvar")["p_opt"]),
            "qaoa_p_feasible": med(lambda r: qa(r, "mean")["p_feasible"]),
            "qaoa_shots99": med(lambda r: min(qa(r, "mean")["shots99"], qa(r, "cvar")["shots99"])),
            "random_shots99": med(lambda r: r["random"]["shots99"]),
            "qaoa_found_opt": sum(any(_hit(qa(r, o)["best_of_shots_gap"]) for o in ("mean", "cvar")) for r in rs),
            "annealing_success": med(lambda r: r["annealing"]["success_per_run"]),
            "annealing_found_opt": sum(_hit(r["annealing"]["gap"]) for r in rs),
            "annealing_seconds": med(lambda r: r["annealing"]["seconds"]),
            "heuristic_found_opt": sum(r["heuristic"]["gap"] < 1e-6 for r in rs),
            "heuristic_gap": med(lambda r: r["heuristic"]["gap"]),
            "heuristic_ms": med(lambda r: r["heuristic"]["seconds"] * 1000),
            "cnots": rs[0]["qaoa"][-1]["gates"]["cnots"],
        })
    return rows


def scaling_table() -> list[dict]:
    """What realistic problem sizes would need from a quantum computer (one QAOA layer),
    next to how long the simple classical heuristic takes on the same instance."""
    rows = []
    for kind, size, label in [("route", 5, "5-stop route"), ("route", 10, "10-stop route"),
                              ("route", 20, "20-stop route (a rider's evening)"),
                              ("timetable", 10, "10 exams × 3 slots"),
                              ("split", 20, "20 orders"), ("split", 60, "60 orders")]:
        prob = P.make(kind, size, 0)
        q = prob.qubo()
        g = gate_counts(q, 1)
        t0 = time.perf_counter()
        prob.heuristic()
        rows.append({"label": label, "kind": kind, "qubits": q.n, "cnots_per_layer": g["cnots"],
                     "statevector_gb": (2 ** q.n) * 16 / 1e9,
                     "heuristic_ms": (time.perf_counter() - t0) * 1000})
    return rows


def save(data: dict, path: str) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        raise TypeError(type(o))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, default=default)
