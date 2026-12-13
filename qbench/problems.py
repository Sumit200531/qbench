"""Three real optimisation problems, each encoded as a QUBO.

    DeliveryRoute  - order in which one rider visits m stops and returns to the dark store
    ExamTimetable  - put n exams into k slots so as few students as possible have a clash
    RiderSplit     - split n orders between two riders so each rider's orders are close together

Each problem knows how to: build its QUBO, check whether a bitstring is a valid
solution, score it with the *real* objective (km, clashing students), and solve
itself with a simple classical heuristic of the kind a developer would write first.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .qubo import QUBO

AREAS = ["HSR Layout", "Indiranagar", "BTM Layout", "Jayanagar", "Ejipura", "Domlur",
         "Madiwala", "Bellandur", "JP Nagar", "Wilson Garden", "Adugodi", "Agara"]
COURSES = ["DBMS", "OS", "CN", "DSA", "TOC", "COA", "Maths-III", "ML", "SE", "Compiler"]


class Problem:
    kind = "problem"
    name = ""

    def qubo(self) -> QUBO: ...
    def feasible(self, x) -> bool: ...
    def objective(self, x) -> float: ...   # real-world cost, only meaningful when feasible
    def heuristic(self) -> np.ndarray: ...
    def describe(self, x) -> str: ...
    def to_dict(self) -> dict: ...

    @property
    def unit(self) -> str:
        return ""

    def score(self, x) -> float | None:
        x = np.asarray(x)
        return self.objective(x) if self.feasible(x) else None


# --------------------------------------------------------------------------- route
@dataclass
class DeliveryRoute(Problem):
    """One rider leaves the dark store, visits every stop once, and comes back.

    Variable x[s, t] = 1 means stop s is visited t-th. That needs m*m qubits for m stops,
    which is the main reason routing is hard for today's quantum hardware.
    """
    names: list[str]
    coords: np.ndarray          # (m+1, 2) in km, row 0 is the depot
    penalty: float | None = None
    kind: str = field(default="route", init=False)

    @classmethod
    def random(cls, m: int, seed: int = 0) -> "DeliveryRoute":
        rng = np.random.default_rng(seed)
        coords = np.vstack([[0.0, 0.0], rng.uniform(-4, 4, size=(m, 2))])
        if m <= len(AREAS):
            stops = list(rng.choice(AREAS, size=m, replace=False))
        else:  # bigger instances (scaling table only) reuse areas with a block number
            stops = [f"{AREAS[i % len(AREAS)]} {i // len(AREAS) + 1}" for i in range(m)]
        names = ["Dark store (Koramangala)"] + stops
        return cls(names=names, coords=coords)

    @property
    def m(self) -> int:
        return len(self.coords) - 1

    @property
    def name(self) -> str:
        return f"Delivery route, {self.m} stops"

    @property
    def unit(self) -> str:
        return "km"

    @property
    def dist(self) -> np.ndarray:
        d = np.linalg.norm(self.coords[:, None, :] - self.coords[None, :, :], axis=-1)
        return np.round(d * 1.3, 2)  # 1.3 = rough road-vs-straight-line factor

    def var(self, stop: int, pos: int) -> int:  # stop in 0..m-1 (excluding depot)
        return stop * self.m + pos

    def qubo(self) -> QUBO:
        m, d = self.m, self.dist
        A = self.penalty if self.penalty is not None else 3.0 * d.max()
        q = QUBO(m * m, [f"{self.names[s + 1]}@{t + 1}" for s in range(m) for t in range(m)])
        for s in range(m):  # each stop visited exactly once
            q.add_squared({self.var(s, t): 1.0 for t in range(m)}, 1.0, A)
        for t in range(m):  # each position holds exactly one stop
            q.add_squared({self.var(s, t): 1.0 for s in range(m)}, 1.0, A)
        for s in range(m):
            q.add_linear(self.var(s, 0), d[0, s + 1])          # depot -> first stop
            q.add_linear(self.var(s, m - 1), d[s + 1, 0])      # last stop -> depot
        for t in range(m - 1):
            for u in range(m):
                for v in range(m):
                    if u != v:
                        q.add_quadratic(self.var(u, t), self.var(v, t + 1), d[u + 1, v + 1])
        return q

    def order(self, x) -> list[int] | None:
        X = np.asarray(x).reshape(self.m, self.m)  # [stop, pos]
        if not (X.sum(0) == 1).all() or not (X.sum(1) == 1).all():
            return None
        return [int(np.argmax(X[:, t])) + 1 for t in range(self.m)]

    def feasible(self, x) -> bool:
        return self.order(x) is not None

    def tour_length(self, order: list[int]) -> float:
        path = [0] + list(order) + [0]
        d = self.dist
        return float(sum(d[a, b] for a, b in zip(path, path[1:])))

    def objective(self, x) -> float:
        return self.tour_length(self.order(x))

    def encode(self, order: list[int]) -> np.ndarray:
        x = np.zeros(self.m * self.m, dtype=np.int8)
        for t, s in enumerate(order):
            x[self.var(s - 1, t)] = 1
        return x

    def heuristic(self) -> np.ndarray:
        """Nearest neighbour, then 2-opt until no improvement."""
        d, left, cur, order = self.dist, set(range(1, self.m + 1)), 0, []
        while left:
            cur = min(left, key=lambda s: d[cur, s])
            order.append(cur)
            left.remove(cur)
        improved = True
        while improved:
            improved = False
            for i, j in itertools.combinations(range(len(order)), 2):
                cand = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                if self.tour_length(cand) < self.tour_length(order) - 1e-9:
                    order, improved = cand, True
        return self.encode(order)

    def describe(self, x) -> str:
        o = self.order(x)
        if o is None:
            return "invalid route (a stop is skipped or visited twice)"
        stops = " → ".join(self.names[s] for s in o)
        return f"Dark store → {stops} → back, {self.tour_length(o):.1f} km"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "names": self.names, "coords": self.coords.round(3).tolist()}


# --------------------------------------------------------------------------- timetable
@dataclass
class ExamTimetable(Problem):
    """Assign each exam to one of k slots. conflicts[(a, b)] = students taking both exams.

    Variable x[c, s] = 1 means exam c is in slot s (n*k qubits).
    """
    courses: list[str]
    slots: int
    conflicts: dict[tuple[int, int], int]
    penalty: float | None = None
    kind: str = field(default="timetable", init=False)

    @classmethod
    def random(cls, n: int, k: int = 3, seed: int = 0, density: float = 0.55) -> "ExamTimetable":
        rng = np.random.default_rng(seed)
        conflicts = {}
        for a, b in itertools.combinations(range(n), 2):
            if rng.random() < density:
                conflicts[(a, b)] = int(rng.integers(2, 40))
        courses = COURSES[:n] if n <= len(COURSES) else [f"Course {i + 1}" for i in range(n)]
        return cls(courses=courses, slots=k, conflicts=conflicts)

    @property
    def n(self) -> int:
        return len(self.courses)

    @property
    def name(self) -> str:
        return f"Exam timetable, {self.n} exams × {self.slots} slots"

    @property
    def unit(self) -> str:
        return "students with a clash"

    def var(self, c: int, s: int) -> int:
        return c * self.slots + s

    def qubo(self) -> QUBO:
        deg = np.zeros(self.n)
        for (a, b), w in self.conflicts.items():
            deg[a] += w
            deg[b] += w
        A = self.penalty if self.penalty is not None else 1.5 * deg.max() + 1
        q = QUBO(self.n * self.slots,
                 [f"{c}@slot{s + 1}" for c in self.courses for s in range(self.slots)])
        for c in range(self.n):
            q.add_squared({self.var(c, s): 1.0 for s in range(self.slots)}, 1.0, A)
        for (a, b), w in self.conflicts.items():
            for s in range(self.slots):
                q.add_quadratic(self.var(a, s), self.var(b, s), w)
        return q

    def assignment(self, x) -> list[int] | None:
        X = np.asarray(x).reshape(self.n, self.slots)
        if not (X.sum(1) == 1).all():
            return None
        return [int(np.argmax(r)) for r in X]

    def feasible(self, x) -> bool:
        return self.assignment(x) is not None

    def clashes(self, slots: list[int]) -> int:
        return sum(w for (a, b), w in self.conflicts.items() if slots[a] == slots[b])

    def objective(self, x) -> float:
        return float(self.clashes(self.assignment(x)))

    def encode(self, slots: list[int]) -> np.ndarray:
        x = np.zeros(self.n * self.slots, dtype=np.int8)
        for c, s in enumerate(slots):
            x[self.var(c, s)] = 1
        return x

    def heuristic(self) -> np.ndarray:
        """Greedy: place the most-conflicted exam first, each in its cheapest slot; then
        move single exams while that reduces clashes."""
        w = np.zeros((self.n, self.n))
        for (a, b), v in self.conflicts.items():
            w[a, b] = w[b, a] = v
        slots = [-1] * self.n
        for c in np.argsort(-w.sum(1)):
            cost = [sum(w[c, o] for o in range(self.n) if slots[o] == s) for s in range(self.slots)]
            slots[c] = int(np.argmin(cost))
        improved = True
        while improved:
            improved = False
            for c in range(self.n):
                for s in range(self.slots):
                    cand = slots.copy()
                    cand[c] = s
                    if self.clashes(cand) < self.clashes(slots):
                        slots, improved = cand, True
        return self.encode(slots)

    def describe(self, x) -> str:
        a = self.assignment(x)
        if a is None:
            return "invalid timetable (an exam has no slot or two slots)"
        parts = []
        for s in range(self.slots):
            exams = ", ".join(self.courses[c] for c in range(self.n) if a[c] == s)
            parts.append(f"slot {s + 1}: {exams or '(free)'}")
        return "; ".join(parts) + f" ({self.clashes(a)} students clash)"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "courses": self.courses, "slots": self.slots,
                "conflicts": [[a, b, w] for (a, b), w in self.conflicts.items()]}


# --------------------------------------------------------------------------- split
@dataclass
class RiderSplit(Problem):
    """Split n orders evenly between two riders, keeping each rider's orders close together.

    Variable x_i = 1 means order i goes to rider B (n qubits). Cost = total distance between
    orders that share a rider; the 50/50 split is a hard constraint.
    """
    coords: np.ndarray
    penalty: float | None = None
    kind: str = field(default="split", init=False)

    @classmethod
    def random(cls, n: int, seed: int = 0) -> "RiderSplit":
        if n % 2:
            raise ValueError("RiderSplit needs an even number of orders")
        rng = np.random.default_rng(seed)
        # orders come from a few neighbourhoods, like real demand
        centres = rng.uniform(-4, 4, size=(3, 2))
        coords = centres[rng.integers(0, 3, size=n)] + rng.normal(0, 1.0, size=(n, 2))
        return cls(coords=coords)

    @property
    def n(self) -> int:
        return len(self.coords)

    @property
    def name(self) -> str:
        return f"Rider split, {self.n} orders"

    @property
    def unit(self) -> str:
        return "km (sum of within-rider distances)"

    @property
    def dist(self) -> np.ndarray:
        return np.round(np.linalg.norm(self.coords[:, None] - self.coords[None], axis=-1), 3)

    def qubo(self) -> QUBO:
        n, d = self.n, self.dist
        B = self.penalty if self.penalty is not None else 0.6 * n * d.max()
        q = QUBO(n, [f"order{i + 1}" for i in range(n)])
        # same rider = x_i x_j + (1-x_i)(1-x_j) = 1 - x_i - x_j + 2 x_i x_j
        for i, j in itertools.combinations(range(n), 2):
            q.add_constant(d[i, j])
            q.add_linear(i, -d[i, j])
            q.add_linear(j, -d[i, j])
            q.add_quadratic(i, j, 2 * d[i, j])
        q.add_squared({i: 1.0 for i in range(n)}, n / 2, B)
        return q

    def feasible(self, x) -> bool:
        return int(np.sum(x)) * 2 == self.n

    def objective(self, x) -> float:
        x, d = np.asarray(x), self.dist
        same = (x[:, None] == x[None, :])
        return float(np.triu(d * same, 1).sum())

    def heuristic(self) -> np.ndarray:
        """Split by the direction of greatest spread, then swap pairs while it helps."""
        c = self.coords - self.coords.mean(0)
        axis = np.linalg.svd(c, full_matrices=False)[2][0]
        x = np.zeros(self.n, dtype=np.int8)
        x[np.argsort(c @ axis)[self.n // 2:]] = 1
        improved = True
        while improved:
            improved = False
            for i in np.where(x == 0)[0]:
                for j in np.where(x == 1)[0]:
                    y = x.copy()
                    y[i], y[j] = 1, 0
                    if self.objective(y) < self.objective(x) - 1e-9:
                        x, improved = y, True
                        break
                if improved:
                    break
        return x

    def describe(self, x) -> str:
        x = np.asarray(x)
        if not self.feasible(x):
            return f"unbalanced split ({int(x.sum())} vs {self.n - int(x.sum())} orders)"
        a = [str(i + 1) for i in np.where(x == 0)[0]]
        b = [str(i + 1) for i in np.where(x == 1)[0]]
        return f"rider A: orders {', '.join(a)}; rider B: orders {', '.join(b)} ({self.objective(x):.1f} km)"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "coords": self.coords.round(3).tolist()}


def make(kind: str, size: int, seed: int = 0) -> Problem:
    if kind == "route":
        return DeliveryRoute.random(size, seed)
    if kind == "timetable":
        return ExamTimetable.random(size, 3, seed)
    if kind == "split":
        return RiderSplit.random(size, seed)
    raise ValueError(f"unknown problem kind {kind!r}")
