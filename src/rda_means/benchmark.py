"""CPU-only development benchmark; NOT the full GPU-P2 reproduction runner.
One-thread data preparation, original data registry, fixed seeds, independent
cap fits with train-only selection. No legacy result imports or resume yet.
"""
import argparse, csv, json, platform, time
from pathlib import Path
from importlib.metadata import version
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from .model import execution_context
from ._engine.rda_matched_init_v157 import fit_rda, shared_centers, hash_centers
from ._engine.rda_sparse import score
from ._engine import rda_datasets as ds
from ._engine.gpu_p2_cap_search import search_caps

SEEDS = tuple(range(961501, 961506))
BUDGETS = (5.,50.,500.,1000.,2000.,10000.,60000.)
METHODS = ('RDA-CPU','Lloyd','Elkan','MiniBatchKMeans')

def run(out, smoke=False, datasets=None, csr_index="auto"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ('run.json','results.csv','cap_audit.json')):
        raise FileExistsError('Use a fresh output directory; resume not implemented in this development runner')
    cases = tuple(datasets or (('digits_k16','csr_n4000_d512_k16_p01') if smoke else ds.PILOT))
    if len(set(cases)) != len(cases) or not set(cases) <= set(ds.PILOT):
        raise ValueError('Use distinct datasets from the 21-case registry')
    seeds = SEEDS[:1] if smoke else SEEDS
    budgets = BUDGETS[:3] if smoke else BUDGETS
    manifest = dict(csr_index=csr_index,smoke=smoke, datasets=cases, seeds=seeds, budgets_ms=budgets, methods=METHODS,
                    threads=1, platform=platform.platform(), packages={p:version(p) for p in ('numpy','scipy','scikit-learn','numba','threadpoolctl')},
                    protocol='development_cpu_fit_only_v1', cap_search='smoke_limited_1_2_5' if smoke else 'original_dynamic_grid', complete=False)
    (out/'run.json').write_text(json.dumps(manifest, indent=2))
    rows=[]; audit=[]
    with execution_context(1):
        for name in cases:
            for seed in seeds:
                X,V,T,k=ds.make_data(name,seed)
                hashes = {f'{n}_sha256':ds.sha_data(z) for n,z in [('train',X),('val',V),('test',T)]}
                for kind in ('random','kmeans++'):
                    expected=hash_centers(shared_centers(X,k,seed,kind))
                    def record(method,b,C,dt,stage,cap):
                        ready=C is not None and np.isfinite(dt) and dt<=b+1e-8
                        row=dict(dataset=name,seed=seed,init=kind,method=method,threads=1,budget_ms=b,
                                 selected_csr_index=report_index.get('selected_csr_index') if method=='RDA-CPU' else None,
                                 ready=bool(ready),status='COMPLETE' if ready else 'TIMEOUT',
                                 time_ms=float(dt) if ready else None,stage=stage,iterations=cap,init_sha256=expected,**hashes)
                        row.update({n:score(z,C) if ready else None for n,z in [('train',X),('val',V),('test',T)]})
                        rows.append(row)
                    for _ in range(2):fit_rda(X,k,seed,kind,(2000.,),csr_index=csr_index)
                    report_index={}
                    states=fit_rda(X,k,seed,kind,budgets,csr_index=csr_index,index_report=report_index)
                    for b in budgets:
                        s=states[b];record('RDA-CPU',b,s['centers'] if s['ready'] else None,s['time_ms'],s['stage'],-1)
                    for method in METHODS[1:]:
                        candidates=[]
                        def fit(cap):
                            t=time.perf_counter();C0=shared_centers(X,k,seed,kind)
                            if hash_centers(C0)!=expected:raise RuntimeError('Initial centroid hash mismatch')
                            if method=='MiniBatchKMeans':
                                km=MiniBatchKMeans(n_clusters=k,init=C0,n_init=1,max_iter=int(cap),batch_size=min(2048,X.shape[0]),random_state=seed,reassignment_ratio=0.,tol=0.,max_no_improvement=None)
                            else:
                                km=KMeans(n_clusters=k,init=C0,n_init=1,max_iter=int(cap),tol=1e-7,algorithm=method.lower(),random_state=seed)
                            km.fit(X);C=np.array(km.cluster_centers_,dtype=np.float64,copy=True);dt=(time.perf_counter()-t)*1000
                            return C,dt,int(km.n_iter_)
                        for _ in range(2):fit(1)
                        def probe(cap):
                            C,dt,actual=fit(cap)
                            if dt<=max(budgets)+1e-8:candidates.append((score(X,C),dt,cap,C))
                            return dict(elapsed_ms=dt,actual_iterations=actual,official_early_stop=method!='MiniBatchKMeans' and 0<actual<int(cap))
                        report=search_caps(probe,budgets,grid=(1,2,5),refine=0) if smoke else search_caps(probe,budgets)
                        audit.append(dict(dataset=name,seed=seed,init=kind,method=method,**report))
                        for b in budgets:
                            eligible=[c for c in candidates if c[1]<=b+1e-8]
                            if eligible:
                                _,dt,cap,C=min(eligible,key=lambda z:(z[0],z[1],z[2]));record(method,b,C,dt,'OFFICIAL_FIT',cap)
                            else:record(method,b,None,float('nan'),'NOT_READY',None)
                    assert hashes=={f'{n}_sha256':ds.sha_data(z) for n,z in [('train',X),('val',V),('test',T)]}, 'Input mutation'
                print(name,seed,'complete',flush=True)
    with (out/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'cap_audit.json').write_text(json.dumps(audit,indent=2))
    assert len(rows)==len(cases)*len(seeds)*2*len(METHODS)*len(budgets)
    manifest['complete']=True;manifest['rows']=len(rows)
    (out/'run.json').write_text(json.dumps(manifest,indent=2))
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--dataset',action='append',choices=ds.PILOT)
    p.add_argument("--csr-index",choices=("auto","linked","packed"),default="auto")
    a=p.parse_args();print(run(a.out,a.smoke,a.dataset,a.csr_index))
if __name__=='__main__':main()
