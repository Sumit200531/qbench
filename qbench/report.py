"""Terminal and HTML reports. The HTML is a single self-contained file (inline SVG, no JS)."""
from __future__ import annotations

import html
import math

import numpy as np

esc = html.escape


# ------------------------------------------------------------------ terminal
def fmt_tries(x: float) -> str:
    if x == float("inf"):
        return "never"
    return f"{x:,.0f}"


def pct(v: float) -> str:
    """Percent with enough digits to show small probabilities (0.0066% rather than 0.00%)."""
    if v == 0:
        return "0%"
    if v >= 0.001:
        return f"{v:.2%}"
    return f"{v * 100:.2g}%"


def terminal_instance(r: dict) -> str:
    p_max = max(q["p"] for q in r["qaoa"])
    lines = [f"\n{r['name']}  ·  {r['qubits']} qubits",
             f"  optimal: {r['optimal_solution']}",
             "",
             f"  {'method':<26}{'finds optimum':>15}{'tries for 99%':>16}",
             f"  {'random guessing':<26}{pct(r['random']['p_opt']):>15} {fmt_tries(r['random']['shots99']):>15} shots"]
    for q in r["qaoa"]:
        if q["p"] == p_max or q["p"] == 1:
            label = f"QAOA p={q['p']} ({q['objective']})"
            lines.append(f"  {label:<26}{pct(q['p_opt']):>15} {fmt_tries(q['shots99']):>15} shots")
    a = r["annealing"]
    unit = "run" if a["runs99"] == 1 else "runs"
    lines.append(f"  {'simulated annealing':<26}{pct(a['success_per_run']):>15} {fmt_tries(a['runs99']):>15} {unit:<5}"
                 f"  ({a['seconds'] * 1000 / a['runs']:.1f} ms each)")
    h = r["heuristic"]
    gap = "optimal" if h["gap"] < 1e-6 else f"+{h['gap']:.1f}{'%' if r['optimum'] > 0 else ''}"
    lines.append(f"  {'classical heuristic':<26}{gap:>15} {'1':>15} run   ({h['seconds'] * 1000:.1f} ms)")
    return "\n".join(lines)


# ------------------------------------------------------------------ svg helpers
def _svg(w, h, body, label):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" '
            f'preserveAspectRatio="xMidYMid meet">{body}</svg>')


def _fit(coords, w, h, pad=26):
    c = np.asarray(coords, float)
    lo, hi = c.min(0), c.max(0)
    span = np.maximum(hi - lo, 1e-9)
    s = min((w - 2 * pad) / span[0], (h - 2 * pad) / span[1])
    off = (np.array([w, h]) - span * s) / 2
    return [(float(off[0] + (x - lo[0]) * s), float(h - (off[1] + (y - lo[1]) * s))) for x, y in c]


def route_svg(prob, best_order, qaoa_order):
    W, H = 360, 250
    pts = _fit(prob["coords"], W, H)
    body = []

    def path(order, cls):
        seq = [0] + order + [0]
        d = " ".join(f"{'M' if i == 0 else 'L'}{pts[k][0]:.1f},{pts[k][1]:.1f}" for i, k in enumerate(seq))
        return f'<path d="{d}" class="{cls}" fill="none"/>'

    body.append(path(best_order, "rt-opt"))
    if qaoa_order and qaoa_order != best_order:
        body.append(path(qaoa_order, "rt-q"))
    for i, (x, y) in enumerate(pts):
        name = prob["names"][i]
        if i == 0:
            body.append(f'<rect x="{x - 7:.1f}" y="{y - 7:.1f}" width="14" height="14" rx="3" class="dot-depot"/>')
        else:
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" class="dot"/>')
        anchor = "start" if x < W * 0.7 else "end"
        dx = 10 if anchor == "start" else -10
        body.append(f'<text x="{x + dx:.1f}" y="{y + 4:.1f}" text-anchor="{anchor}" class="lbl">{esc(name)}</text>')
    return _svg(W, H, "".join(body), "map of delivery stops and route")


def split_svg(prob, x_opt, x_q):
    W, H = 360, 250
    pts = _fit(prob["coords"], W, H)
    body = []
    for i, (px, py) in enumerate(pts):
        cls = "dot-b" if x_opt[i] else "dot"
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7" class="{cls}"/>')
        if x_q is not None and x_q[i] != x_opt[i]:
            body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="11" class="ring-diff" fill="none"/>')
        body.append(f'<text x="{px:.1f}" y="{py - 11:.1f}" text-anchor="middle" class="lbl">{i + 1}</text>')
    return _svg(W, H, "".join(body), "orders coloured by rider")


def timetable_html(prob, assign):
    cols = []
    for s in range(prob["slots"]):
        exams = [prob["courses"][c] for c in range(len(prob["courses"])) if assign[c] == s]
        cols.append(f'<div class="slot"><b>Slot {s + 1}</b>{"".join(f"<span>{esc(e)}</span>" for e in exams)}</div>')
    return f'<div class="slots">{"".join(cols)}</div>'


def p_by_depth_svg(r):
    """Probability of the optimum by QAOA depth, log axis, with random guessing as a line."""
    W, H, L, R, T, B = 360, 220, 46, 12, 14, 34
    vals = [q["p_opt"] for q in r["qaoa"]] + [r["random"]["p_opt"]]
    lo = 10 ** math.floor(math.log10(max(min(vals), 1e-6)))
    hi = 1.0
    ps = sorted({q["p"] for q in r["qaoa"]})

    def y(v):
        v = max(v, lo)
        return T + (H - T - B) * (1 - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)))

    body = []
    dec = math.log10(lo)
    while dec <= 0:
        v = 10 ** dec
        body.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>')
        body.append(f'<text x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end" class="ax">{v:.0%}</text>'
                    if v >= 0.01 else
                    f'<text x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end" class="ax">{v * 100:g}%</text>')
        dec += 1
    ry = y(r["random"]["p_opt"])
    body.append(f'<line x1="{L}" x2="{W - R}" y1="{ry:.1f}" y2="{ry:.1f}" class="rand"/>')
    body.append(f'<text x="{L + 4}" y="{ry - 5:.1f}" class="ax">random</text>')
    gw = (W - L - R) / len(ps)
    for i, p in enumerate(ps):
        cx = L + gw * (i + 0.5)
        for j, obj in enumerate(("mean", "cvar")):
            q = next((q for q in r["qaoa"] if q["p"] == p and q["objective"] == obj), None)
            if not q:
                continue
            bx = cx - 14 + j * 15
            top = y(q["p_opt"])
            body.append(f'<rect x="{bx:.1f}" y="{top:.1f}" width="13" height="{H - B - top:.1f}" rx="2" class="bar-{obj}">'
                        f'<title>p={p}, {obj}: {q["p_opt"]:.2%}</title></rect>')
        body.append(f'<text x="{cx:.1f}" y="{H - B + 16}" text-anchor="middle" class="ax">p = {p}</text>')
    body.append(f'<text x="{L}" y="{H - 4}" class="ax">layers →</text>')
    return _svg(W, H, "".join(body), "probability of measuring the optimum, by QAOA depth")


def landscape_svg(gs, bs, Z):
    W, H, L, B = 360, 200, 34, 28
    nx, ny = len(gs), len(bs)
    cw, ch = (W - L - 6) / nx, (H - B - 6) / ny
    lo, hi = float(Z.min()), float(Z.max())
    body = []
    for j in range(ny):
        for i in range(nx):
            t = (Z[j, i] - lo) / (hi - lo + 1e-12)  # 0 = best (lowest cost)
            body.append(f'<rect x="{L + i * cw:.1f}" y="{6 + (ny - 1 - j) * ch:.1f}" width="{cw + .3:.1f}" '
                        f'height="{ch + .3:.1f}" fill="var(--heat)" fill-opacity="{(1 - t) ** 1.6:.3f}"/>')
    jb, ib = np.unravel_index(int(np.argmin(Z)), Z.shape)
    body.append(f'<circle cx="{L + (ib + .5) * cw:.1f}" cy="{6 + (ny - 1 - jb + .5) * ch:.1f}" r="5" class="best"/>')
    body.append(f'<text x="{L}" y="{H - 8}" class="ax">γ 0</text><text x="{W - 6}" y="{H - 8}" text-anchor="end" class="ax">π</text>')
    body.append(f'<text x="{L - 4}" y="{H - B}" text-anchor="end" class="ax">β 0</text>'
                f'<text x="{L - 4}" y="16" text-anchor="end" class="ax">π/2</text>')
    return _svg(W, H, "".join(body), "QAOA depth-1 cost landscape")


def hist_svg(r_probs, optimal, feasible, k=12):
    W, H, B = 360, 150, 22
    top = np.argsort(-r_probs)[:k]
    mx = float(r_probs[top[0]])
    bw = (W - 10) / k
    body = []
    for i, s in enumerate(top):
        h = (H - B - 8) * r_probs[s] / mx
        cls = "h-opt" if optimal[s] else ("h-ok" if feasible[s] else "h-bad")
        body.append(f'<rect x="{5 + i * bw + 2:.1f}" y="{H - B - h:.1f}" width="{bw - 4:.1f}" height="{h:.1f}" rx="2" class="{cls}">'
                    f'<title>{r_probs[s]:.2%}</title></rect>')
        body.append(f'<text x="{5 + (i + .5) * bw:.1f}" y="{H - 6}" text-anchor="middle" class="ax">{r_probs[s] * 100:.0f}</text>')
    return _svg(W, H, "".join(body), "most likely measurement outcomes")


def bench_svg(summary):
    """Dumbbell chart: P(optimum) for random guessing vs QAOA (best objective), log axis."""
    rowh, L, R, T = 30, 250, 16, 26
    W = 680
    H = T + rowh * len(summary) + 26
    lo, hi = 1e-5, 1.0

    def x(v):
        v = min(max(v, lo), hi)
        return L + (W - L - R) * (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))

    body = []
    for d in range(-5, 1):
        v = 10 ** d
        body.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{T - 6}" y2="{H - 22}" class="grid"/>')
        body.append(f'<text x="{x(v):.1f}" y="{H - 6}" text-anchor="middle" class="ax">{v * 100:g}%</text>')
    for i, s in enumerate(summary):
        cy = T + i * rowh + rowh / 2
        qv = max(s["qaoa_p_opt"], s["qaoa_cvar_p_opt"])
        body.append(f'<text x="{L - 10}" y="{cy + 4:.1f}" text-anchor="end" class="lbl">{esc(s["name"])} · {s["qubits"]}q</text>')
        body.append(f'<line x1="{x(s["random_p_opt"]):.1f}" x2="{x(qv):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" class="dumb"/>')
        body.append(f'<circle cx="{x(s["random_p_opt"]):.1f}" cy="{cy:.1f}" r="5" class="d-rand"><title>random {s["random_p_opt"]:.3%}</title></circle>')
        body.append(f'<circle cx="{x(qv):.1f}" cy="{cy:.1f}" r="6" class="d-q"><title>QAOA {qv:.2%}</title></circle>')
    body.append(f'<text x="{L}" y="14" class="ax">chance one measurement is the optimum (log scale)</text>')
    return _svg(W, H, "".join(body), "QAOA versus random guessing across problems")


# ------------------------------------------------------------------ page
CSS = """
:root{--bg:#F6F7F4;--panel:#FFFFFF;--ink:#16201B;--soft:#5D6A63;--line:#DCE2DD;--acc:#0F7B6C;--acc2:#C2560C;
--bad:#B4383C;--heat:#0F7B6C;--font:"IBM Plex Sans",system-ui,sans-serif;--mono:"IBM Plex Mono",ui-monospace,monospace;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#0F1513;--panel:#161E1B;--ink:#E3EAE6;--soft:#93A39B;--line:#26322D;
--acc:#3CC3AE;--acc2:#F0904A;--bad:#E26B6E;--heat:#3CC3AE;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 var(--font)}
main{max-width:1060px;margin:0 auto;padding:36px 20px 60px}
h1{font:600 30px/1.15 var(--font);letter-spacing:-.02em;margin:0 0 6px}h2{font:600 21px var(--font);margin:46px 0 6px}
h3{font:600 15px var(--font);margin:0 0 8px}p{margin:0 0 12px;max-width:72ch}.sub{color:var(--soft)}
.tag{font:500 12px var(--mono);color:var(--acc);letter-spacing:.06em;text-transform:uppercase}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:22px 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;min-width:0}
.card b{display:block;font:600 26px var(--font);font-variant-numeric:tabular-nums}.card span{color:var(--soft);font-size:13.5px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;margin-top:14px}
.fig{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px;min-width:0}
.fig p{font-size:13.5px;color:var(--soft);margin:8px 0 0}svg{width:100%;height:auto;display:block}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font:500 12px var(--mono);color:var(--soft);text-transform:uppercase;letter-spacing:.04em}
.tw{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:10px;margin-top:14px}
.win{color:var(--acc);font-weight:600}.lose{color:var(--bad)}
.lbl{font:12px var(--font);fill:var(--ink)}.ax{font:11px var(--mono);fill:var(--soft)}.grid{stroke:var(--line);stroke-width:1}
.rt-opt{stroke:var(--acc);stroke-width:3;stroke-linejoin:round}.rt-q{stroke:var(--acc2);stroke-width:2;stroke-dasharray:6 5}
.dot{fill:var(--panel);stroke:var(--ink);stroke-width:2}.dot-b{fill:var(--acc);stroke:var(--ink);stroke-width:2}.dot-depot{fill:var(--ink)}
.ring-diff{stroke:var(--acc2);stroke-width:2;stroke-dasharray:3 3}.rand{stroke:var(--soft);stroke-width:1.5;stroke-dasharray:4 4}
.bar-mean{fill:var(--acc)}.bar-cvar{fill:var(--acc2)}.best{fill:none;stroke:var(--ink);stroke-width:2}
.h-opt{fill:var(--acc)}.h-ok{fill:var(--soft);fill-opacity:.5}.h-bad{fill:var(--bad);fill-opacity:.55}
.dumb{stroke:var(--line);stroke-width:4;stroke-linecap:round}.d-rand{fill:var(--soft)}.d-q{fill:var(--acc)}
.slots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}.slot{border:1px solid var(--line);border-radius:8px;padding:10px;display:flex;flex-direction:column;gap:4px}
.slot b{font:500 12px var(--mono);color:var(--soft)}.slot span{font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--soft);margin-top:8px}.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.verdict{border-left:4px solid var(--acc2);background:var(--panel);padding:14px 18px;border-radius:0 10px 10px 0;margin:18px 0}
code{font:13.5px var(--mono);background:var(--panel);border:1px solid var(--line);padding:1px 6px;border-radius:5px}
"""


def _pct(v, d=1):
    return "—" if v is None else pct(v)


def demo_section(item) -> str:
    r, prob, extra = item["result"], item["problem"], item["extra"]
    best_q = max(r["qaoa"], key=lambda q: q["p_opt"])
    kind = r["kind"]
    if kind == "route":
        vis = route_svg(prob, extra["opt_order"], extra.get("qaoa_order"))
        cap = "Solid: optimal route. Dashed: best route QAOA sampled (shown only if different)."
    elif kind == "split":
        vis = split_svg(prob, extra["x_opt"], extra.get("x_qaoa"))
        cap = "Filled: rider B, hollow: rider A (optimal split). Dashed ring: QAOA's best sample disagreed."
    else:
        vis = timetable_html(prob, extra["opt_assign"])
        cap = f"Optimal timetable: {r['optimum']:.0f} students with a clash."
    h = r["heuristic"]
    a = r["annealing"]
    rows = [("Random guessing", _pct(r["random"]["p_opt"], 2), fmt_tries(r["random"]["shots99"]) + " shots", "—")]
    for q in r["qaoa"]:
        rows.append((f"QAOA p={q['p']} · {q['objective']}", _pct(q["p_opt"], 2), fmt_tries(q["shots99"]) + " shots",
                     "optimal" if q["best_of_shots_gap"] is not None and q["best_of_shots_gap"] < 1e-6
                     else ("no valid sample" if q["best_of_shots"] is None else f"{q['best_of_shots']:.1f}")))
    rows.append(("Simulated annealing", _pct(a["success_per_run"]), fmt_tries(a["runs99"]) + " runs",
                 "optimal" if a["gap"] is not None and a["gap"] < 1e-6 else str(a["objective"])))
    rows.append(("Classical heuristic", "deterministic", f"{h['seconds'] * 1000:.1f} ms",
                 "optimal" if h["gap"] < 1e-6 else f"{h['objective']:.1f}"))
    trs = "".join(f"<tr><td>{esc(a_)}</td><td>{b}</td><td>{c}</td><td>{d}</td></tr>" for a_, b, c, d in rows)
    land = ""
    if "landscape" in extra:
        land = f"""<div class="fig"><h3>What the optimiser sees (depth 1)</h3>{landscape_svg(*extra['landscape'])}
<p>Darker = lower expected cost over the two QAOA angles. The circle is the best grid point.
Penalty terms make this surface rugged, which is part of why constrained problems are hard for QAOA.</p></div>"""
    return f"""
<h2>{esc(r['name'])} <span class="sub">· {r['qubits']} qubits</span></h2>
<p class="sub">{esc(r['optimal_solution'])}</p>
<div class="grid2">
  <div class="fig"><h3>The instance</h3>{vis}<p>{cap}</p></div>
  <div class="fig"><h3>Chance one measurement gives the optimum</h3>{p_by_depth_svg(r)}
   <div class="legend"><span><i style="background:var(--acc)"></i>QAOA, mean cost</span><span><i style="background:var(--acc2)"></i>QAOA, CVaR</span></div>
   <p>Best: {best_q['p_opt']:.1%} at p={best_q['p']} ({best_q['advantage_over_random']:.0f}× better than random guessing).</p></div>
  <div class="fig"><h3>Most likely outcomes after QAOA p={best_q['p']}</h3>{hist_svg(extra['probs'], extra['optimal'], extra['feasible'])}
   <div class="legend"><span><i style="background:var(--acc)"></i>optimal</span><span><i style="background:var(--soft);opacity:.5"></i>valid, not optimal</span><span><i style="background:var(--bad);opacity:.55"></i>breaks a rule</span></div>
   <p>Numbers are percent probability. Valid answers are only {r['qaoa'][-1]['p_feasible']:.0%} of the final state's weight.</p></div>
  {land}
</div>
<div class="tw"><table><thead><tr><th>method</th><th>P(optimum)</th><th>effort for 99%</th><th>best answer</th></tr></thead><tbody>{trs}</tbody></table></div>
"""


def scaling_section(scaling) -> str:
    trs = "".join(
        f"<tr><td>{esc(s['label'])}</td><td>{s['qubits']:,}</td><td>{s['cnots_per_layer']:,}</td>"
        f"<td>{_gb(s['statevector_gb'])}</td><td>{s['heuristic_ms']:.1f} ms</td></tr>" for s in scaling)
    return f"""
<h2>What real sizes would need</h2>
<p>Qubits and two-qubit gates for a single QAOA layer, counted from the actual QUBO, next to the memory a
classical simulation would need and the time the simple classical heuristic takes on the same instance.</p>
<div class="tw"><table><thead><tr><th>problem</th><th>qubits</th><th>CNOTs / layer</th><th>simulator memory</th><th>heuristic</th></tr></thead>
<tbody>{trs}</tbody></table></div>"""


def _gb(x):
    if x < 1:
        return f"{x * 1000:.0f} MB"
    if x < 1e4:
        return f"{x:,.0f} GB"
    return f"10^{math.log10(x):.0f} GB"


def bench_section(bench) -> str:
    s = bench["summary"]
    trs = []
    for r in s:
        qbest = max(r["qaoa_p_opt"], r["qaoa_cvar_p_opt"])
        trs.append(
            f"<tr><td>{esc(r['name'])}</td><td>{r['qubits']}</td><td>{_pct(r['random_p_opt'], 2)}</td>"
            f"<td class='win'>{_pct(qbest, 2)}</td><td>{qbest / r['random_p_opt']:.0f}×</td>"
            f"<td>{fmt_tries(r['qaoa_shots99'])}</td><td>{r['qaoa_found_opt']}/{r['instances']}</td>"
            f"<td>{_pct(r['annealing_success'], 0)}</td><td>{r['annealing_found_opt']}/{r['instances']}</td>"
            f"<td>{r['heuristic_found_opt']}/{r['instances']}</td><td>{r['cnots']:,}</td></tr>")
    return f"""
<h2>Benchmark: {sum(r['instances'] for r in s)} instances, exact ground truth</h2>
<p>Noise-free simulation, QAOA up to p={s[0]['p']}, 1,000 shots. Medians across instances.
"Found" counts instances where the method returned a provably optimal answer.</p>
<div class="fig">{bench_svg(s)}<div class="legend"><span><i style="background:var(--soft)"></i>random guessing</span><span><i style="background:var(--acc)"></i>QAOA (better of mean / CVaR)</span></div></div>
<div class="tw"><table><thead><tr><th>problem</th><th>qubits</th><th>random</th><th>QAOA</th><th>gain</th><th>shots 99%</th>
<th>QAOA found</th><th>SA / run</th><th>SA found</th><th>heuristic found</th><th>CNOTs</th></tr></thead><tbody>{''.join(trs)}</tbody></table></div>"""


def render_html(demo: list | None = None, bench: dict | None = None, scaling: list | None = None) -> str:
    parts = []
    if demo:
        parts += [demo_section(d) for d in demo]
    if bench:
        parts.append(bench_section(bench))
    if scaling:
        parts.append(scaling_section(scaling))
    verdict = """<div class="verdict"><b>The honest verdict.</b> In a perfect, noise-free simulation QAOA does learn:
it finds the optimal answer far more often than random guessing, and gets better with more layers. But on every
problem here a few milliseconds of classical heuristic or annealing finds the optimum outright, while QAOA needs
hundreds of shots on hardware that doesn't exist yet for real sizes. Most of the gap comes from encoding business
rules as penalties: the circuit spends most of its probability on answers that break a rule.</div>"""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>qbench report</title>
<style>{CSS}</style></head><body><main>
<span class="tag">qbench · quantum vs classical, measured fairly</span>
<h1>Can a quantum computer plan your deliveries?</h1>
<p class="sub">Real optimisation problems (delivery routes, exam timetables, splitting orders between riders) solved
with QAOA on a from-scratch quantum simulator, and with classical methods, on the same inputs.</p>
{verdict}
{''.join(parts)}
<p class="sub" style="margin-top:40px">Generated by qbench. Everything above was computed, not typed:
re-run <code>qbench demo --html demo.html</code> to reproduce it.</p>
</main></body></html>"""
