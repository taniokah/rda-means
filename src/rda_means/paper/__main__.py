"""RDA-means CPU comparisons. Independent calls by budget, one thread per fit."""
import argparse
import csv
import json
import platform
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, pairwise_distances_argmin
from .. import __version__
from ..model import execution_context
from .._engine import rda_datasets as ds
from .._engine.rda_sparse import score
from .._engine.rda_matched_init_v157 import hash_centers, shared_centers
from . import documents, solvers as sv
from .stats import summarize

DOCS = ('NGtime','Reuters','LD')
SMOKE = ('digits_k16','csr_n4000_d512_k16_p01')
PROFILES = {
    'smoke': (SMOKE,sv.BASIC,961501,1,[500]),
    'pilot': (ds.PILOT,sv.METHODS,961501,5,list(sv.POLICY)),
    'sa': (('digits_k16','gauss_n1200_d128_k32','gauss_n5000_d96_k64',SMOKE[1]),
           ('RDA-auto',)+sv.SA,976501,30,list(sv.POLICY)),
    'documents': (DOCS,('RDA-auto','RDA-I','RDA-C','Smartigan','k-sums','e-means'),
                  992101,12,[1000,5000,10000])}

def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=PROFILES,default='smoke')
    p.add_argument('--datasets',nargs='+',choices=ds.PILOT+DOCS)
    p.add_argument('--methods',nargs='+',choices=sv.METHODS)
    p.add_argument('--init',nargs='+',choices=('random','kmeans++'),default=['random','kmeans++'])
    p.add_argument('--seeds',type=int,nargs='+')
    p.add_argument('--budgets',type=int,nargs='+')
    p.add_argument('--ks',type=int,nargs='+',help='Override cluster count')
    p.add_argument('--cap',type=int,help='Override sweep/epoch caps for non-RDA, non-SA, non-Hartigan methods')
    p.add_argument('--dense-mib',type=int,default=1024,help='Maximum single Faiss dense input buffer')
    p.add_argument('--cache',default='cache')
    p.add_argument('--out',required=True)
    a = p.parse_args()
    cases,methods,start,count,budgets = PROFILES[a.profile]
    a.datasets = a.datasets or list(cases)
    a.methods = a.methods or list(methods)
    a.seeds = a.seeds or list(range(start,start+count))
    a.budgets = sorted(a.budgets or budgets)
    if a.profile=='documents' and not a.ks:
        a.ks = [32,128,512,1024]
    for values in (a.methods,a.init,a.datasets,a.budgets,a.seeds,a.ks or []):
        if len(values)!=len(set(values)):
            p.error('Duplicate entries')
    if min(a.seeds)<0 or max(a.seeds)>2147483647 or min(a.budgets)<=0 or min(a.ks or [2])<2 or a.dense_mib<1 or (a.cap is not None and a.cap<1):
        p.error('Invalid seed, budget, K, memory limit or cap')
    if sv.SA[1] in a.methods and not set(a.budgets)<=sv.POLICY.keys():
        p.error('Calibrated SA requires a published budget from '+str(list(sv.POLICY)))
    return a

def inputs(name,seed):
    if name in DOCS:
        x,v,t,k,info,y,clean = documents.data(name,seed)
        return x,v,t,k,y,clean
    x,v,t,k = ds.make_data(name,seed)
    if sparse.issparse(x):
        # All solvers must seed on the same float64 canonical matrix as native RDA.
        x,v,t = [z.astype(np.float64,copy=False).tocsr() for z in (x,v,t)]
        for z in (x,v,t):
            z.sum_duplicates()
            z.sort_indices()
    return x,v,t,k,None,None

def warm(methods,csr):
    x = (sparse.random(640,64,.12,format='csr',random_state=11) if csr
         else np.random.default_rng(2).random((640,64)))
    for m in methods:
        if sv.unsupported(m,x,64):
            continue
        for k in ([12,128] if csr and m=='RDA-auto' else [12]):
            h = hash_centers(shared_centers(x,k,11,'random'))
            for attempt in range(2):
                state,_,_ = sv.fit(x,k,11,'random',m,500,2,h)
                if state['ready'] and state['stage'] not in ('assigned','indexed_initial','selected_initial_state'):
                    break

def run(a):
    out = Path(a.out)
    documents.cache = Path(a.cache)
    for name in set(a.datasets).intersection(DOCS):
        if not (documents.cache/(name+'.json')).exists():
            raise FileNotFoundError('Prepare documents first with python -m rda_means.paper.documents --cache '+a.cache)
    out.mkdir(parents=True,exist_ok=False)
    packages = {}
    for name in ('numpy','numba','scipy','scikit-learn','faiss-cpu','sparsekmeans','python-graphblas','threadpoolctl'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    manifest = dict(protocol='independent-cpu-v043',version=__version__,options=vars(a),
                    packages=packages,platform=platform.platform(),python=platform.python_version(),
                    threads=1,complete=False)
    def save():
        (out/'run.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save()
    sv.configure(a.methods)
    rows = []
    warmed = set()
    writer = None
    with execution_context(1), (out/'results.csv').open('w',newline='') as f:
        for name in a.datasets:
            for s in a.seeds:
                x,v,t,default_k,y,clean = inputs(name,s)
                csr = sparse.issparse(x)
                if csr not in warmed:
                    warm(a.methods,csr)
                    warmed.add(csr)
                hashes = [ds.sha_data(z) for z in (x,v,t)]
                for k in (a.ks or [default_k]):
                    if k>x.shape[0]:
                        raise ValueError('K exceeds training set size')
                    for init in a.init:
                        h = hash_centers(shared_centers(x,k,s,init))
                        for b in a.budgets:
                            rng = np.random.default_rng([s,k,b,int(init=='random')])
                            for order,m in enumerate(rng.permutation(a.methods).tolist()):
                                cap = a.cap or sv.DOC_CAPS.get(f'{name}_{k}',{}).get(m,
                                    100 if m=='Smartigan' else 1000 if m.startswith('k-sums') else 10)
                                reason = sv.unsupported(m,x,a.dense_mib)
                                row = dict(dataset=name,k=k,seed=s,init=init,budget_ms=b,method=m,order=order,
                                    cap=None if m in sv.RDA or m in sv.SA or m in sv.hartigan.HARTIGAN else cap,
                                    status=reason or 'TIMEOUT',ready=False,strict=False,stage=None,
                                    selected_csr_index=None,csr_index_reason=None,checkpoint_ms=None,wall_ms=None,
                                    train_mse=None,val_mse=None,test_mse=None,clean_mse=None,ari=None,
                                    init_reference_sha256=h,train_sha256=hashes[0],val_sha256=hashes[1],
                                    test_sha256=hashes[2],center_sha256=None)
                                if not reason:
                                    state,wall,meta = sv.fit(x,k,s,init,m,b,cap,h)
                                    row.update(wall_ms=wall,stage=state['stage'],**meta)
                                    if state['ready']:
                                        c = np.ascontiguousarray(state['centers'],dtype='d')
                                        row.update(status='READY',ready=True,strict=wall<=b,checkpoint_ms=state['time_ms'],
                                            train_mse=score(x,c),val_mse=score(v,c) if v.shape[0] else None,
                                            test_mse=score(t,c),center_sha256=hash_centers(c))
                                        if y is not None:
                                            valid = y>=0
                                            pred = pairwise_distances_argmin(t,c)
                                            row.update(clean_mse=score(t[clean],c),ari=adjusted_rand_score(y[valid],pred[valid]))
                                        del c
                                    del state
                                if writer is None:
                                    writer = csv.DictWriter(f,fieldnames=list(row))
                                    writer.writeheader()
                                writer.writerow(row)
                                f.flush()
                                rows.append(row)
                            print(name,k,s,init,b,'ms',len(rows),'rows',flush=True)
                if hashes!=[ds.sha_data(z) for z in (x,v,t)]:
                    raise RuntimeError('Input mutation')
    stats = summarize(rows)
    if stats:
        with (out/'paired.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(stats[0]))
            writer.writeheader()
            writer.writerows(stats)
    manifest.update(complete=True,rows=len(rows),ready=sum(r['ready'] for r in rows))
    save()
    print('READY',manifest['ready'],'/',len(rows))
    if not manifest['ready']:
        raise SystemExit('No usable checkpoint. Inspect results.csv')

if __name__=='__main__':
    run(parse())
