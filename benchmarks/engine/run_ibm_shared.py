
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
          'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import sys, time, json, hashlib, inspect, traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy import sparse
import hkmeans.hkmeans_main as hm
from hkmeans import HKMeans

work,kind,seed,max_iter=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
w=Path(work)
X=sparse.load_npz(str(w/'train.npz')) if kind=='csr' else np.load(str(w/'train.npy'))
C0=np.ascontiguousarray(np.load(str(w/'C0.npy')),dtype=np.float64)
labels_init=np.asarray(np.load(str(w/'labels_init.npy')),dtype=np.int32)
Cseed=np.asarray(np.load(str(w/'C0_seed.npy')),dtype=np.float64)
assert C0.shape==(len(np.unique(labels_init)),X.shape[1])
assert labels_init.shape==(X.shape[0],)
assert np.isfinite(C0).all() and labels_init.min()==0 and labels_init.max()==len(C0)-1

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

expected_hash=digest(C0)
expected_labels_hash=digest(labels_init)
counts=np.bincount(labels_init,minlength=len(C0))
A=sparse.csr_matrix((np.ones(len(labels_init),dtype=np.float64),
                    (labels_init,np.arange(len(labels_init)))),shape=(len(C0),len(labels_init)))
sums=A@X
if sparse.issparse(sums): sums=sums.toarray()
expected_means=np.asarray(sums,dtype=np.float64)/counts[:,None]
assert np.allclose(C0,expected_means,rtol=1e-12,atol=1e-12)

audit={'status':'unverified','library':'hartigan-kmeans==0.0.6',
       'expected_C0_sha256':expected_hash,
       'expected_initial_labels_sha256':expected_labels_hash,
       'seed_C0_sha256':digest(Cseed),'events':[]}
original_partition=hm.Partition
source=inspect.getsource(original_partition.__init__)
(w/'source_diagnostics.txt').write_text(
    'Partition.__init__ source:\n'+source+'\nHKMeans.hkmeans_single:\n'+
    inspect.getsource(HKMeans.hkmeans_single),encoding='utf-8')

class InitialPartitionRNG:
    def __init__(self, rng):
        self._rng=rng
        self.used=False
    def permutation(self, arg):
        if isinstance(arg,np.ndarray) and arg.shape==(len(labels_init),):
            if self.used:
                raise RuntimeError('IBM attempted more than one initial partition')
            self.used=True
            audit['events'].append({'type':'external_labels_used',
                                    'labels_sha256':digest(labels_init)})
            return labels_init.copy()
        return self._rng.permutation(arg)
    def __getattr__(self,name):
        return getattr(self._rng,name)

class ForcedPartition(original_partition):
    def __init__(self,n_samples,n_features,n_clusters,x,random_state,optimizer,v_optimizer):
        if (n_samples!=X.shape[0] or n_features!=X.shape[1] or n_clusters!=C0.shape[0]):
            raise ValueError('Unexpected IBM Partition dimensions')
        proxy=InitialPartitionRNG(random_state)
        super().__init__(n_samples,n_features,n_clusters,x,proxy,optimizer,v_optimizer)
        if not proxy.used or not np.array_equal(self.labels,labels_init):
            raise RuntimeError('IBM Partition did not preserve external labels')
        observed=np.asarray(self.t_centroid_avg,dtype=np.float64)
        max_error=float(np.max(np.abs(observed-C0)))
        if not np.allclose(observed,C0,rtol=1e-10,atol=1e-10):
            raise RuntimeError('IBM initial centroid mismatch: %.6g'%max_error)
        if not np.array_equal(np.asarray(self.t_size),counts):
            raise RuntimeError('IBM initial cluster counts mismatch')
        audit['events'].append({'type':'ibm_initial_centers_verified',
                                'max_abs_center_error':max_error,
                                'initial_counts':counts.tolist()})

try:
    kwargs=dict(n_clusters=int(C0.shape[0]),random_state=seed,n_init=1,
                max_iter=max_iter,n_jobs=1,verbose=False,optimizer_type='C')
    start=time.perf_counter()
    with patch.object(hm,'Partition',ForcedPartition):
        model=HKMeans(**kwargs).fit(X)
    elapsed=time.perf_counter()-start
    events=audit['events']
    if (len([e for e in events if e['type']=='external_labels_used'])!=1 or
        len([e for e in events if e['type']=='ibm_initial_centers_verified'])!=1):
        raise RuntimeError('The IBM common initialization path was not executed once')
    centers=np.asarray(model.cluster_centers_,dtype=np.float64)
    labels=np.asarray(model.labels_,dtype=np.int32)
    if not np.isfinite(centers).all() or centers.shape!=C0.shape or labels.shape!=labels_init.shape:
        raise RuntimeError('IBM returned invalid centers or labels')
    np.save(str(w/'centers.npy'),centers)
    np.save(str(w/'labels.npy'),labels)
    audit['status']='initial_partition_and_centers_verified'
    (w/'meta.json').write_text(json.dumps({
        'fit_seconds':elapsed,
        'common_initial_centers_verified':True,
        'initial_centers_sha256':expected_hash,
        'initial_labels_sha256':expected_labels_hash,
        'init_mode':'external_partition_common_mean_C0',
        'iterations':int(getattr(model,'n_iter_',-1)),
        'threads_requested':1,
        'python':sys.version.split()[0]
    },indent=2),encoding='utf-8')
finally:
    (w/'init_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
