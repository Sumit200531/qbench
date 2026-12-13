"""Command line:  qbench demo | qbench bench | qbench solve"""
from __future__ import annotations

import argparse
import json
import sys

from . import bench as B
from . import problems as P
from . import report as R
from .qaoa import QAOA

DEMO = [("route", 4, 2), ("timetable", 4, 3), ("split", 12, 3)]   # (kind, size, QAOA depth)


def _extra(prob: P.Problem, res: dict, landscape: bool) -> dict:
    st = res.pop("_state")
    extra = {"probs": st["probs"], "optimal": st["optimal"], "feasible": st["feasible"]}
    xq = st["best_bits"]
    if prob.kind == "route":
        extra["opt_order"] = prob.order(st["x_opt"])
        extra["qaoa_order"] = prob.order(xq) if xq is not None else None
    elif prob.kind == "split":
        extra["x_opt"] = [int(v) for v in st["x_opt"]]
        xq = None if xq is None else [int(v) for v in xq]
        if xq is not None and sum(a != b for a, b in zip(xq, extra["x_opt"])) > len(xq) // 2:
            xq = [1 - v for v in xq]  # same split with riders A and B swapped; compare like with like
        extra["x_qaoa"] = xq
    else:
        extra["opt_assign"] = prob.assignment(st["x_opt"])
    if landscape:
        extra["landscape"] = QAOA(prob.qubo()).landscape(40)
    return extra


def cmd_demo(args) -> int:
    print("qbench demo · same problems, quantum vs classical (noise-free simulation)")
    items = []
    for kind, size, p in DEMO:
        prob = P.make(kind, size, args.seed)
        res = B.run_instance(prob, seed=args.seed, p_max=p, keep_state=True)
        print(R.terminal_instance(res))
        items.append({"result": res, "problem": prob.to_dict(),
                      "extra": _extra(prob, res, landscape=(kind == "timetable"))})
    scaling = B.scaling_table()
    print("\nWhat real sizes would need (one QAOA layer):")
    for s in scaling:
        print(f"  {s['label']:<36}{s['qubits']:>6,} qubits {s['cnots_per_layer']:>9,} CNOTs"
              f"   classical heuristic {s['heuristic_ms']:.1f} ms")
    if args.html:
        bench = None
        if args.bench:
            with open(args.bench, encoding="utf-8") as f:
                bench = json.load(f)
        with open(args.html, "w", encoding="utf-8") as f:
            f.write(R.render_html(demo=items, bench=bench, scaling=scaling))
        print(f"\nHTML report written to {args.html}")
    return 0


def cmd_bench(args) -> int:
    data = B.run_suite(args.suite)
    print()
    print(f"{'problem':<38}{'qubits':>7}{'random':>9}{'QAOA':>9}{'gain':>7}{'QAOA found':>12}{'SA found':>10}{'heur found':>12}")
    for r in data["summary"]:
        q = max(r["qaoa_p_opt"], r["qaoa_cvar_p_opt"])
        print(f"{r['name']:<38}{r['qubits']:>7}{r['random_p_opt']:>9.2%}{q:>9.2%}{q / r['random_p_opt']:>6.0f}x"
              f"{r['qaoa_found_opt']:>8}/{r['instances']}{r['annealing_found_opt']:>8}/{r['instances']}"
              f"{r['heuristic_found_opt']:>10}/{r['instances']}")
    print(f"\n{len(data['results'])} instances in {data['seconds']:.0f}s")
    if args.json:
        B.save(data, args.json)
        print(f"results saved to {args.json}")
    if args.html:
        with open(args.html, "w", encoding="utf-8") as f:
            f.write(R.render_html(bench=data, scaling=data["scaling"]))
        print(f"HTML report written to {args.html}")
    return 0


def cmd_solve(args) -> int:
    prob = P.make(args.problem, args.size, args.seed)
    if prob.qubo().n > 20:
        print(f"{prob.qubo().n} qubits is beyond what this laptop simulator handles quickly (max ~20).")
        return 1
    res = B.run_instance(prob, seed=args.seed, p_max=args.p)
    print(R.terminal_instance(res))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="qbench", description="Quantum (QAOA) vs classical optimisation, measured fairly.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run one instance of each problem and explain the result")
    d.add_argument("--html", help="also write a self-contained HTML report")
    d.add_argument("--bench", help="include a saved benchmark JSON in the HTML report")
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=cmd_demo)
    b = sub.add_parser("bench", help="run the benchmark suite")
    b.add_argument("--suite", choices=list(B.SUITES), default="standard")
    b.add_argument("--json", help="save raw results")
    b.add_argument("--html", help="write an HTML report")
    b.set_defaults(fn=cmd_bench)
    s = sub.add_parser("solve", help="solve one random instance")
    s.add_argument("problem", choices=["route", "timetable", "split"])
    s.add_argument("size", type=int, help="stops / exams / orders")
    s.add_argument("--p", type=int, default=3, help="QAOA layers")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_solve)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
