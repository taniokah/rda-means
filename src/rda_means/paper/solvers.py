"""Single-thread CPU solvers. Ledger, epochs and emeans follow S32 publication points."""
import contextlib
import io
from time import perf_counter_ns as clock
import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans, MiniBatchKMeans
from .._engine.rda_matched_init_v157 import fit_rda, shared_centers, hash_centers
from . import ks, smart, sa_baseline, hartigan

RDA = {'RDA-auto': 'auto', 'RDA-I': 'linked', 'RDA-C': 'packed'}
BASIC = ('RDA-auto','Smartigan','k-sums','k-sums-Is','Lloyd','Elkan','MiniBatch')
OPTIONAL = ('Faiss','e-means','SparseLloyd','SparseElkan')
SA = ('SA-Recompute','SA-Delta-Calibrated')
METHODS = BASIC + ('RDA-I','RDA-C') + hartigan.HARTIGAN + SA + OPTIONAL
# Frozen SA-FINAL (accept0, alpha, sweep_factor).
POLICY = {5:(.2,.8,.25),50:(.2,.9,.25),500:(.2,.9,.25),
          1000:(.2,.8,1),2000:(.2,.95,1),10000:(.2,.95,1),60000:(.8,.99,4)}
DOC_CAPS = {'Reuters_32': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 100, 'e-means': 5}, 'Reuters_128': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 94, 'e-means': 3}, 'Reuters_512': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 21, 'e-means': 1}, 'Reuters_1024': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 10, 'e-means': 1}, 'NGtime_32': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 100, 'e-means': 2}, 'NGtime_128': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 54, 'e-means': 1}, 'NGtime_512': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 11, 'e-means': 1}, 'NGtime_1024': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 6, 'e-means': 1}, 'LD_32': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 100, 'e-means': 4}, 'LD_128': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 56, 'e-means': 3}, 'LD_512': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 13, 'e-means': 1}, 'LD_1024': {'RDA-C': 1000, 'k-sums': 1000, 'Smartigan': 6, 'e-means': 1}}

def as_dense(x):
    return x.astype('f').toarray() if sparse.issparse(x) else np.ascontiguousarray(x,dtype='f')

class Ledger:
    def __init__(self,init_ns,limits):
        self.limits=limits
        self.stop=limits[-1]
        self.start=clock()-init_ns
        self.out={};self.events=[];self.last=0
    def elapsed(self):return clock()-self.start
    def expired(self):return self.elapsed()>=self.stop
    def publish(self,c,stage,meta):
        t=self.elapsed()
        if t>self.stop:return
        c.flags.writeable=False
        self.events.append([t,stage])
        self.last=t
        for b in self.limits:
            if t<=b:self.out[b]=(c,t,stage,meta)
def epochs(x,c0,s,a,cap,w):
    y,S,h,q,xx,*rest=args=ks.prepare(x,c0) if a.startswith('k-sums') else smart.prepare(x,c0)
    if w.expired():return
    normsum=np.bincount(y,weights=xx,minlength=len(h)) if a.startswith('k-sums') else None
    rng=np.random.default_rng([s,60421,0] if a.startswith('k-sums') else [s,32017,0])
    def send(stage,ep,nrows,m):
        w.publish((S.T/h[:,None]).copy(order='C'),stage,dict(epoch=ep,rows=nrows,moves=m))
    send('assigned',0,0,0)
    for j in range(cap):
        if w.expired():return
        order=rng.permutation(len(y));count=0
        for lo in range(0,len(y),256):
            if w.expired():return
            block=order[lo:lo+256]
            if a.startswith('k-sums'):n,_=ks.sweep(*args,block,int(a=='k-sums-Is'),normsum)
            else:n,_=smart.sweep(*args,block,1.5-.5*j/cap)
            count+=n
            if w.expired():return
            if lo+len(block)==len(y):send('sweep',j+1,len(y),count)
            elif w.elapsed()-w.last>=250000000:send('block',j+1,lo+len(block),count)
        if count==0:break
def emeans(x,c0,s,cap,w):
    k,d=c0.shape
    from faiss.contrib.e_means import NumpyEmeans
    from faiss.contrib.e_means.e_means import _epoch_seed
    model=NumpyEmeans(d,k,nepochs=cap,batch_law='auto',seed=s,capture_assignments=False)
    dense=as_dense(x)
    if w.expired():return
    keep=model._training_subset(len(dense))
    if keep is not None:dense=dense[keep]
    n=len(dense)
    model.begin(n,np.ascontiguousarray(c0,dtype='f'))
    bs=model.recipe['batch_size']
    for epoch,rows in enumerate(model.recipe['epoch_rows']):
        order=np.random.RandomState(_epoch_seed(model.seed,epoch)).permutation(n)
        for lo in range(0,rows,bs):
            if w.expired():return
            batch=order[lo:min(lo+bs,rows)]
            model.update(model._accumulate(dense,batch))
            if w.expired():return
            end=lo+len(batch)==rows
            if end:model.end_epoch()
            if w.expired():return
            meta=dict(epoch=epoch+1,rows=lo+len(batch),batch_size=bs)
            w.publish(model.current_centroids().copy(),'epoch' if end else 'batch',meta)
    if not w.expired():w.publish(model.finalize(),'finalized',meta)

def external(x, c0, seed, method, cap):
    k, d = c0.shape
    if method == 'Faiss':
        import faiss
        model = faiss.Kmeans(d,k,niter=cap,nredo=1,seed=seed,gpu=False,
                             max_points_per_centroid=x.shape[0])
        model.train(as_dense(x),init_centroids=np.ascontiguousarray(c0,dtype='f'))
        return model.centroids.copy()
    if method.startswith('Sparse'):
        import graphblas as gb
        from sparsekmeans import ElkanKmeans, LloydKmeans
        base = ElkanKmeans if method=='SparseElkan' else LloydKmeans
        injected = []
        class Match(base):
            def _initialize_centroids(self, Xgb):
                injected.append(True)
                return gb.io.from_scipy_sparse(sparse.csr_matrix(c0))
        model = Match(n_clusters=k,n_threads=1,max_iter=cap,tol=1e-4,
                      random_state=seed,use_gpu=False)
        with contextlib.redirect_stdout(io.StringIO()):
            model.fit(x)
        if injected != [True]:
            raise RuntimeError('SparseKmeans did not accept shared centers')
        return model.centroids.to_dense(fill_value=0)
    opts = dict(n_clusters=k,n_init=1,init=c0,random_state=seed,max_iter=cap)
    if method=='MiniBatch':
        model = MiniBatchKMeans(**opts,batch_size=min(2048,x.shape[0]),
                                reassignment_ratio=0.,tol=0.,max_no_improvement=None)
    elif method in ('Lloyd','Elkan'):
        model = KMeans(**opts,tol=1e-7,algorithm=method.lower())
    else:
        raise ValueError(method)
    return model.fit(x).cluster_centers_.copy()

def unsupported(method, x, limit_mib):
    csr = sparse.issparse(x)
    if not csr and method in ('RDA-C','RDA-I','SparseElkan','SparseLloyd'):
        return 'CSR_ONLY'
    if csr and method=='RDA-C' and np.any(x.data<0):
        return 'NONNEGATIVE_CSR_ONLY'
    if csr and method=='Hartigan-fullK':
        return 'DENSE_ONLY'
    if method in ('e-means','Faiss') and x.shape[0]*x.shape[1]*4>limit_mib*2**20:
        return 'DENSE_BUFFER_LIMIT'

def configure(methods):
    if set(methods) & {'Faiss','e-means'}:
        import faiss
        faiss.omp_set_num_threads(1)
        if 'e-means' in methods:
            from faiss.contrib.e_means import NumpyEmeans
    if set(methods) & {'SparseLloyd','SparseElkan'}:
        import graphblas as gb
        import sparsekmeans
        gb.ss.config['nthreads']=1

def fit(x,k,seed,init,method,ms,cap,expected):
    """One independent call. Time includes initialization. Scoring is external."""
    meta = {}
    start = clock()
    if method in RDA:
        state = fit_rda(x,k,seed,init,[ms],csr_index=RDA[method],index_report=meta)[ms]
    elif method in hartigan.HARTIGAN:
        state = hartigan.fit_hartigan(x,k,seed,init,[ms],variant=method)[ms]
    elif method in SA:
        args = (.8,.95,1.) if method==SA[0] else POLICY[ms]
        states, info = sa_baseline.fit_sa(x,k,seed,init,[ms],method==SA[0],*args)
        state = states[ms]
        if info['init_sha256'] != expected:
            raise RuntimeError('SA initializer mismatch')
    else:
        w = Ledger(0,[ms*1000000])
        w.start = start
        c0 = shared_centers(x,k,seed,init)
        if not w.expired():
            if method in ('k-sums','k-sums-Is','Smartigan'):
                epochs(x,c0,seed,method,cap,w)
            elif method=='e-means':
                emeans(x,c0,seed,cap,w)
            else:
                w.publish(external(x,c0,seed,method,cap),'fit',{})
        if w.out:
            c,t,stage,_ = w.out[w.stop]
            state = dict(ready=True,time_ms=t/1e6,centers=c,stage=stage)
        else:
            state = dict(ready=False,time_ms=None,centers=None,stage='not_ready')
    wall = (clock()-start)/1e6
    if method not in RDA and method not in hartigan.HARTIGAN and method not in SA:
        if hash_centers(c0)!=expected:
            raise RuntimeError('Shared initialization changed')
    if state['ready']:
        if not 0<=state['time_ms']<=ms+1e-8:
            raise RuntimeError('Ineligible checkpoint')
        c = state['centers']
        if c.shape!=(k,x.shape[1]) or not np.isfinite(c).all():
            raise RuntimeError('Invalid center matrix')
    return state,wall,meta
