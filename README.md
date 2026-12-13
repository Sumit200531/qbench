# qbench

**Can a quantum computer plan your deliveries yet?** qbench answers that with measurements instead of hype.

It takes three everyday optimisation problems, encodes them the way quantum computers need (as QUBOs), solves them with **QAOA on a quantum simulator written from scratch**, and solves the *same inputs* with classical methods. Every answer is checked against the exact optimum.

| Problem | What it decides | Qubits |
|---|---|---|
| **Delivery route** | the order a rider visits *m* stops and returns to the dark store | *m*² |
| **Exam timetable** | which of 3 slots each exam goes in, minimising students with a clash | 3 × exams |
| **Rider split** | which of two riders takes each order (50/50), keeping each rider's orders close | orders |

```
$ qbench demo

Delivery route, 4 stops  ·  16 qubits
  optimal: Dark store → Wilson Garden → Madiwala → Domlur → Agara → back, 26.1 km

  method                      finds optimum   tries for 99%
  random guessing                   0.0031%         150,900 shots
  QAOA p=1 (mean)                     0.20%           2,257 shots
  QAOA p=2 (mean)                     0.50%             923 shots
  QAOA p=1 (cvar)                     0.25%           1,862 shots
  QAOA p=2 (cvar)                     1.04%             440 shots
  simulated annealing                12.50%              35 runs   (4.6 ms each)
  classical heuristic               optimal               1 run   (0.2 ms)
```

`qbench demo --html demo.html` writes the full report with route maps, probability charts and the optimiser's cost landscape.

## Results

`qbench bench`: 21 instances (3 random instances of each of 7 problem sizes), noise-free simulation, QAOA up to 3 layers, 1,000 shots per run. "P(optimum)" is the chance that a single measurement is the optimal answer (median across instances; QAOA = the better of the two training objectives).

| Problem | Qubits | Random guess | QAOA | Gain | Shots for 99% | QAOA found optimum | Annealing found | Heuristic found |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Delivery route, 3 stops | 9 | 0.39% | 14.8% | 38× | 29 | 3/3 | 3/3 | 3/3 |
| Delivery route, 4 stops | 16 | 0.0031% | 2.6% | 854× | 175 | 3/3 | 3/3 | 3/3 |
| Exam timetable, 4 exams | 12 | 0.59% | 17.3% | 30× | 25 | 3/3 | 3/3 | 3/3 |
| Exam timetable, 5 exams | 15 | 0.055% | 7.4% | 135× | 60 | 3/3 | 3/3 | 3/3 |
| Rider split, 8 orders | 8 | 0.78% | 5.2% | 7× | 87 | 3/3 | 3/3 | 3/3 |
| Rider split, 12 orders | 12 | 0.049% | 0.41% | 8× | 1,118 | 3/3 | 3/3 | 3/3 |
| Rider split, 16 orders | 16 | 0.0031% | 0.03% | 10× | 15,454 | 1/3 | 3/3 | 2/3 |

Raw numbers are in [`results/standard.json`](results/standard.json).

### What this shows

1. **QAOA really does learn.** Even at one to three layers it makes the optimal answer 7× to 850× more likely than random guessing, and more layers usually help.
2. **Classical methods still win easily at every size tested.** The simple heuristics take 0.1–4 ms. Annealing on the identical QUBO found the optimum on every instance.
3. **The cost grows fast.** For the rider split, the shots QAOA needs go 87 → 1,118 → 15,454 as the problem grows from 8 to 16 qubits, about 13× more for every 4 qubits, while the classical heuristic stays at a few milliseconds.
4. **Business rules are the bottleneck.** Rules like "visit every stop exactly once" become penalty terms. At the end of training, only 16% of the 4-stop route circuit's probability sits on routes that follow the rules. Most of the circuit's effort goes into not breaking rules rather than into finding short routes.
5. **Real sizes are far away.** One QAOA layer for a 20-stop route needs 400 qubits and about 30,000 CNOT gates, before any routing for real hardware or error correction. The classical heuristic solves that instance in about 40 ms.

So the honest answer today is **no**, and qbench shows by how much and why.

## Keeping the comparison fair

- **Same input:** QAOA and simulated annealing both solve the identical QUBO, with the same penalty weights.
- **Real objective:** answers are judged in kilometres or clashing students, not in QUBO energy.
- **Exact ground truth:** every instance is brute-forced, so "optimal" means provably optimal.
- **Best case for quantum:** the simulation is noise-free, which real hardware is not.
- **A tuned classical rival:** annealing uses a swap move as well as single bit flips. Without it, annealing gets stuck behind the 50/50 penalty and the comparison would flatter quantum.
- **Same success metric:** tries needed for a 99% chance of seeing the optimum: shots for QAOA and random guessing, runs for annealing.

## How it works

**Encoding (`problems.py`, `qubo.py`).** Each problem becomes *minimise E(x) = Σ Qᵢⱼ xᵢ xⱼ* over bits. For the route, x[s,t] = 1 means stop *s* is visited *t*-th. "Each stop once" and "each position once" are added as penalties *A(Σ x − 1)²*, with *A* large enough that breaking a rule never pays. A test checks this on random instances: the lowest-energy bitstring is always a valid, optimal route.

**Simulator (`sim.py`).** A state of *n* qubits is a vector of 2ⁿ complex amplitudes. QAOA needs only two operations. The cost layer *e^(−iγC)* is diagonal, so it is an element-wise multiply. The mixer *e^(−iβX)* on each qubit is applied by reshaping the vector so that qubit's axis is exposed, with no 2ⁿ × 2ⁿ matrix ever built. Tests compare both against textbook Kronecker-product matrices.

**QAOA (`qaoa.py`).** The angles are trained with Nelder–Mead. Depth 1 starts from a grid search, and each deeper circuit starts from the previous one using the INTERP rule. There are two training objectives: mean cost, and CVaR, which only cares about the best 10% of outcomes. Costs are normalised by their standard deviation, computed from the coefficients in Ising form, so nothing uses information a real device wouldn't have.

**Baselines (`classical.py`, `problems.py`).**
- Brute force, for the ground truth.
- Simulated annealing on the QUBO: 64 chains run together with numpy.
- One heuristic per problem: nearest neighbour + 2-opt for routes, greedy placement + local moves for the timetable, and split along the main axis of spread + swaps for the riders.

## Limitations

- Sizes stop at 16 qubits, because simulating 2ⁿ amplitudes on a laptop gets slow beyond about 20.
- The simulation is noise-free. Real devices add gate errors that would lower every QAOA number here.
- Nelder–Mead finds local optima, so adding a layer occasionally makes CVaR results worse. Better optimisers or more restarts would help QAOA a little.
- Penalty weights are chosen to be safe, not tuned. Smaller penalties can help QAOA, at the risk of invalid optima.
- The classical heuristics are simple on purpose. The rider-split heuristic misses the optimum on one 16-order instance.

## Install & use

```bash
git clone https://github.com/Sumit200531/qbench && cd qbench
pip install -e ".[dev]"
pytest                                   # 21 tests, ~3 s
qbench demo --html demo.html             # ~1 minute
qbench solve route 4 --p 3               # one random instance
qbench bench --json results.json         # full benchmark, ~8 minutes
```

## Project layout

```
qbench/
  qubo.py       QUBO container, penalty helper, energy of every bitstring
  problems.py   delivery route, exam timetable, rider split: encodings + heuristics
  sim.py        statevector simulator (gates, phase layer, mixer, sampling)
  qaoa.py       QAOA training (mean / CVaR, INTERP), Ising form, gate counts
  classical.py  brute force, simulated annealing, shots-to-99%
  bench.py      benchmark runner and summaries
  report.py     terminal and HTML reports
  cli.py        qbench demo | bench | solve
tests/          simulator vs textbook matrices, encodings vs brute force, solvers, CLI
```

## Next steps

- **Constraint-preserving mixers** (the XY mixer from the "Quantum Alternating Operator Ansatz"), which never leave valid routes and timetables. This should attack finding 4 directly.
- **Run on real hardware** through Qiskit and a cloud device, to put noise into the numbers.
- **Warm-start QAOA** from the classical heuristic's answer.

## References

- Farhi, Goldstone, Gutmann. *A Quantum Approximate Optimization Algorithm.* arXiv:1411.4028 (2014)
- Lucas. *Ising formulations of many NP problems.* Frontiers in Physics 2:5 (2014)
- Zhou et al. *Quantum Approximate Optimization Algorithm: Performance, Mechanism, and Implementation on Near-Term Devices.* PRX 10, 021067 (2020): INTERP
- Barkoutsos et al. *Improving Variational Quantum Optimization using CVaR.* Quantum 4, 256 (2020)
- Hadfield et al. *From the Quantum Approximate Optimization Algorithm to a Quantum Alternating Operator Ansatz.* Algorithms 12(2), 34 (2019)

## License

MIT
