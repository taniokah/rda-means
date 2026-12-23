"""Within-stratum, seed-paired descriptive intervals and sign tests."""
import math
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest

def summarize(rows, reference='RDA-auto'):
    groups = defaultdict(dict)
    for r in rows:
        group = (r['dataset'],r['k'],r['init'],r['budget_ms'])
        key = (r['seed'],r['method'])
        if key in groups[group]:
            raise ValueError('Duplicate seed and method')
        groups[group][key] = r
    out = []
    for group, records in sorted(groups.items()):
        seeds = sorted({s for s,m in records if m==reference})
        for method in sorted({m for s,m in records} - {reference}):
            pairs = [(records[s,reference],records[s,method]) for s in seeds]
            if not pairs:
                continue
            ready = [(a,b) for a,b in pairs if a['ready'] and b['ready']]
            for metric in ('train_mse','test_mse'):
                wins = losses = 0
                gains = []
                for a,b in ready:
                    x,y = a[metric],b[metric]
                    if not math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-12):
                        wins += int(x<y)
                        losses += int(x>y)
                    if y>0:
                        gains.append(100*(1-x/y))
                p = binomtest(wins,wins+losses).pvalue if wins+losses else 1.
                med = lo = hi = None
                if gains:
                    med = float(np.median(gains))
                if len(gains)>=2:
                    rng = np.random.default_rng(716)
                    boot = np.median(rng.choice(gains,(5000,len(gains))),axis=1)
                    lo,hi = np.quantile(boot,[.025,.975])
                out.append(dict(dataset=group[0],k=group[1],init=group[2],budget_ms=group[3],
                    reference=reference,baseline=method,metric=metric,scheduled=len(pairs),
                    reference_ready=sum(int(a['ready']) for a,b in pairs),
                    baseline_ready=sum(int(b['ready']) for a,b in pairs),
                    both_ready=len(ready),both_returned_in_time=sum(int(a['strict'] and b['strict']) for a,b in ready),
                    wins=wins,ties=len(ready)-wins-losses,losses=losses,relative_pairs=len(gains),
                    median_reduction_pct=med,ci95_low=lo,ci95_high=hi,p=p if ready else None,p_holm=None))
    # Retain all scheduled contrasts in the family, including unavailable ones.
    previous = 0.
    for i,r in enumerate(sorted(out,key=lambda z: 1 if z['p'] is None else z['p'])):
        if r['p'] is not None:
            previous = min(1.,max(previous,(len(out)-i)*r['p']))
            r['p_holm'] = previous
    return out
