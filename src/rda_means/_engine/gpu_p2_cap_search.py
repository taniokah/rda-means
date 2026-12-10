"""Predeclared, timing-only cap search. Each candidate is a separate official fit.
No MSE or validation/test data enters this search. A time envelope is not a
single-run trace; a finite cap grid cannot prove globally optimal coverage.
"""
import math

# Guard against runaway integer/epoch schedules; reaching this guard without
# convergence or crossing is explicitly unresolved, never a successful audit.
MAX_CAP = 1_000_000
GRID = (1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 500, 1000, 2000, 5000,
        10000, 20000, 50000, 100000, 200000, 500000, MAX_CAP)
REFINE_PER_BUDGET = 3


def search_caps(run, budgets, fractional=False, grid=GRID, refine=REFINE_PER_BUDGET):
    """run(cap) returns timing and official early-stop evidence only.
    The caller saves solutions separately. Probe 2 consecutive over-budget
    caps (to reduce sensitivity to timing/schedule jumps), or official early
    stop for a fixed-trajectory algorithm. Then refine measured brackets for
    each deadline. Nonmonotone schedules are explicitly a limitation.
    """
    budgets = tuple(sorted(map(float, budgets)))
    assert budgets and budgets[0] > 0
    top = budgets[-1]
    measured = {}
    phase = {}
    def probe(cap, why):
        cap = float(cap) if fractional else int(cap)
        if cap not in measured:
            r = dict(run(cap))
            assert math.isfinite(r['elapsed_ms']) and r['elapsed_ms'] >= 0
            measured[cap] = r
            phase[cap] = why
        return measured[cap]
    over = 0
    terminal = 'SAFETY_GUARD_REACHED'
    for cap in ((0.25, 0.5) + tuple(grid) if fractional else tuple(grid)):
        r = probe(cap, 'EXPAND')
        if not fractional and r.get('official_early_stop', False):
            terminal = 'OFFICIAL_EARLY_STOP'
            break
        over = over+1 if r['elapsed_ms'] > top else 0
        if over >= 2:
            terminal = 'TWO_MEASURED_CAPS_OVER_MAX_BUDGET'
            break
    # Integer step size for normal algorithms; fractional epochs for e-means.
    # Select only on measured latency. No scores are passed to this function.
    quantum = 0.25 if fractional else 1
    for b in budgets:
        for _ in range(refine):
            feasible = [c for c,r in measured.items() if r['elapsed_ms'] <= b]
            if not feasible: break
            lo = max(feasible)
            above = [c for c,r in measured.items() if c > lo and r['elapsed_ms'] > b]
            if not above: break
            hi = min(above)
            if hi-lo <= quantum: break
            mid = math.floor(((lo+hi)/2)/quantum)*quantum
            if not lo < mid < hi: break
            probe(mid, f'REFINE_{b:g}ms')
    coverage = []
    for b in budgets:
        within = [c for c,r in measured.items() if r['elapsed_ms'] <= b]
        over_caps = [c for c,r in measured.items() if r['elapsed_ms'] > b]
        lo = max(within, default=None)
        hi = min((c for c in over_caps if lo is None or c > lo), default=None)
        converged = any(r.get('official_early_stop',False) and r['elapsed_ms']<=b for r in measured.values()) and not fractional
        if converged: state='OFFICIAL_EARLY_STOP_WITHIN_BUDGET'
        elif lo is None: state='NO_MEASURED_FIT_WITHIN_BUDGET'
        elif hi is not None: state='MEASURED_TIME_BRACKET'
        else: state='UNBRACKETED'
        coverage.append(dict(budget_ms=b,largest_feasible_cap=lo,next_over_budget_cap=hi,state=state))
    return dict(termination=terminal,search_complete=(terminal!='SAFETY_GUARD_REACHED'),
                coverage=coverage,probes=[dict(cap=c,phase=phase[c],**r) for c,r in measured.items()])
