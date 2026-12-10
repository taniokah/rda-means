"""Timing-only bounded candidate search; no fitness values enter scheduling.
Independent official fits, NOT an anytime trace. Censored watchdog trials are
not measurements. A finite search cannot prove optimal coverage.
"""
import math
from gpu_p2_cap_search import MAX_CAP

POLICY = 'adaptive_timing_v1'
MAX_TRIAL_WALL_S = 180.0  # includes warmup, fit, synchronization and scoring
MAX_PROBES_PER_BUDGET = 3
TARGET = 0.95
ACCEPT = 0.90
MAX_GROWTH = 20


def adaptive_search(run, budgets, fractional=False):
    budgets = tuple(sorted(set(map(float, budgets))))
    if not budgets or budgets[0] <= 0: raise ValueError('Invalid budgets')
    q = .25 if fractional else 1
    measured, phases = {}, {}
    def quant(c):
        c = max(q, min(MAX_CAP, math.floor(c/q)*q))
        return float(c) if fractional else int(c)
    def probe(c, phase):
        c = quant(c)
        if c not in measured:
            r = dict(run(c))
            if r.get('censored'):
                if r.get('elapsed_ms') is not None: raise ValueError('Censored fit has no measured latency')
            elif not math.isfinite(r['elapsed_ms']) or r['elapsed_ms'] < 0:
                raise ValueError('Invalid measured latency')
            measured[c], phases[c] = r, phase
        return measured[c]
    def finite(): return sorted((c,r['elapsed_ms']) for c,r in measured.items() if not r.get('censored'))
    def early(b): return not fractional and any(r.get('official_early_stop') and not r.get('censored') and r['elapsed_ms'] <= b for r in measured.values())
    def predict(b, lo, hi):
        pts = finite()
        if len(pts) >= 2:
            # Prefer a local bracket; otherwise use two largest measured caps.
            a,z = (lo,hi) if lo is not None and hi is not None and hi in dict(pts) else (pts[-2][0],pts[-1][0])
            ta,tz = dict(pts)[a],dict(pts)[z]
            slope=(tz-ta)/(z-a) if z>a else 0
            if slope > 0:
                intercept=max(0.,ta-slope*a)
                guess=(TARGET*b-intercept)/slope
            else: guess=(lo*2 if lo else q)
        elif pts:
            c,t=pts[-1];guess=c*TARGET*b/max(t,1e-6)
        else: guess=q
        if lo is not None:
            guess=max(lo+q,min(guess,lo*MAX_GROWTH))
        if hi is not None:
            lower=lo if lo is not None else 0
            if not lower < guess < hi: guess=(lower+hi)/2
        c=quant(guess)
        if c in measured or (hi is not None and c>=hi) or (lo is not None and c<=lo):
            return None
        return c
    # Small fixed probes establish overhead/slope. Stop expansion if they overshoot.
    for c in ((.25,.5,1,2) if fractional else (1,2)):
        r=probe(c,'CALIBRATE')
        if r.get('censored') or r['elapsed_ms']>budgets[-1] or early(budgets[-1]): break
    for b in budgets:
        for _ in range(MAX_PROBES_PER_BUDGET):
            if early(b): break
            pts=finite(); feasible=[c for c,t in pts if t<=b]
            lo=max(feasible,default=None)
            if lo is not None and dict(pts)[lo]>=ACCEPT*b: break
            # Censoring bounds further scheduling, not measured coverage.
            hi=min((c for c,r in measured.items() if (lo is None or c>lo) and (r.get('censored') or r['elapsed_ms']>b)),default=None)
            if lo is None and (hi is None or hi<=q): break
            if lo is not None and (lo>=MAX_CAP or hi is not None and hi-lo<=q): break
            c=predict(b,lo,hi)
            if c is None: break
            probe(c,f'PREDICT_{b:g}ms')
    coverage=[]
    for b in budgets:
        pts=finite();lo=max((c for c,t in pts if t<=b),default=None)
        hi=min((c for c,t in pts if (lo is None or c>lo) and t>b),default=None)
        censor=min((c for c,r in measured.items() if r.get('censored') and (lo is None or c>lo)),default=None)
        state=('OFFICIAL_EARLY_STOP_WITHIN_BUDGET' if early(b) else 'NO_MEASURED_FIT_WITHIN_BUDGET' if lo is None else 'MEASURED_TIME_BRACKET' if hi is not None else 'UNBRACKETED')
        coverage.append(dict(budget_ms=b,largest_feasible_cap=lo,next_over_budget_cap=hi,censored_cap=censor,state=state))
    return dict(protocol=POLICY,termination='ADAPTIVE_FINITE_SEARCH_ENDED',search_complete=not any(r.get('censored') for r in measured.values()),
                globally_optimal_coverage=False,coverage=coverage,probes=[dict(cap=c,phase=phases[c],**r) for c,r in measured.items()])
