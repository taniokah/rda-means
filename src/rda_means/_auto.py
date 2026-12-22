"""Resource-aware adapter utilities; no learning-kernel changes."""
import math
import os
from pathlib import Path
import numpy as np
import numba
from scipy import sparse
from ._budget_coefficients import COEFFICIENTS

MIB = 2**20
POLICIES = {'fast': (1., 500.), 'balanced': (1.5, 2000.), 'quality': (3., 6000.)}
MODES = ('dense_cpu', 'csr_cpu', 'csr_parallel', 'gpu_index', 'gpu_both', 'gpu_dense', 'gpu_dense_rank')
INITIAL_STAGES = {'selected_initial_state', 'indexed_initial', 'initial', 'init_only'}

class ResourceLimitError(RuntimeError):
    """No supported configuration meets the estimated resource constraints."""

def positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int,float,np.integer,np.floating)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return float(value)

def cpu_available():
    count = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    try:
        q,p = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if q != 'max': count = min(count,max(1,int(int(q)/int(p))))
    except (OSError,ValueError,ZeroDivisionError): pass
    return max(1,min(count,numba.config.NUMBA_NUM_THREADS))

def memory_available():
    values=[]
    try:
        values.append(int(os.sysconf('SC_AVPHYS_PAGES'))*int(os.sysconf('SC_PAGE_SIZE')))
    except (ValueError,OSError,AttributeError): pass
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'): values.append(int(line.split()[1])*1024)
    except (OSError,ValueError): pass
    try:
        limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()
        if limit!='max': values.append(max(0,int(limit)-int(Path('/sys/fs/cgroup/memory.current').read_text())))
    except (OSError,ValueError): pass
    return min(values) if values else None

def gpu_available():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount()>0:
            free,total=cp.cuda.runtime.memGetInfo()
            return cp,int(free)
    except Exception: pass
    return None,None

def estimate(n,d,k,csr_bytes,origin,mode,source_bytes=None):
    dense=8*n*d;target=dense if mode in ('dense_cpu','gpu_dense','gpu_dense_rank') else csr_bytes
    source=max(source_bytes or 0,dense if origin=='dense' else csr_bytes)
    ram=source+3*target+8*n*k+64*d*k+64*n+32*256*k
    vram=(24*d*k+8*d if mode=='gpu_index' else csr_bytes+24*d*k+32*256*k+8*d if mode=='gpu_both' else 0)
    if mode in ('gpu_dense','gpu_dense_rank'):
        from ._engine.dense_cuda import estimate_bytes
        vram=estimate_bytes(n,d,k,mode[4:])
    return int(ram),int(vram)

def auto_budget(n,d,k,rho,init,mode,policy,cap):
    b='dense' if mode in ('dense_cpu','gpu_dense','gpu_dense_rank') else 'csr'
    features=(1., math.log(n/5000), math.log(d/512), math.log(k/64), math.log(max(rho,1e-6)/.1),float(init!='random'))
    log_t=sum(x*y for x,y in zip(COEFFICIENTS[b+':'+policy],features))
    factor,floor=POLICIES[policy]
    predicted=math.exp(min(log_t,math.log(1e12)))
    requested=max(floor,predicted*factor)
    return min(cap,requested),predicted,requested,factor

def metadata(X,scan=True):
    n,d=X.shape;csr=sparse.issparse(X)
    if csr:
        nnz=int(X.nnz); storage=int(X.data.nbytes+X.indices.nbytes+X.indptr.nbytes)
        csr_bytes=max(storage,16*nnz+8*(n+1))
    else:
        nnz=int(np.count_nonzero(X)) if scan else None
        storage=int(X.nbytes)
        csr_bytes=16*(nnz if nnz is not None else n*d)+8*(n+1)
    return ('csr' if csr else 'dense',nnz,csr_bytes,storage)

def choose(*,n,d,k,rho,csr_bytes,source_bytes,origin,budget,max_threads,ram,vram,backend,device,parallel_mode,gpu_mode,n_threads,manual_threads=False,guard=False,gpu_block_rows='auto'):
    native='dense_cpu' if origin=='dense' else 'csr_cpu'
    preferred=native if budget<=50 or rho is None else ('csr_cpu' if rho<=.1 else 'dense_cpu')
    if guard: preferred=native
    permitted=[]; rejected=[]
    for mode in MODES:
        isgpu=mode.startswith('gpu'); dest='dense' if mode in ('dense_cpu','gpu_dense','gpu_dense_rank') else 'csr'
        # Auto GPU/parallel remain available explicitly: Pilot 07 never selected either.
        if device=='cuda': allowed=mode=='gpu_'+gpu_mode
        elif device in ('cpu','auto'):
            allowed=(mode=='csr_parallel' if parallel_mode=='indexed' else mode in ('dense_cpu','csr_cpu'))
        else: allowed=False
        if backend=='native' and dest!=origin: allowed=False
        if backend in ('dense','csr') and dest!=backend: allowed=False
        if guard and backend in ('auto','native') and dest!=origin: allowed=False
        mem,gmem=estimate(n,d,k,csr_bytes,origin,mode,source_bytes)
        if allowed and mode in ('gpu_dense','gpu_dense_rank'):
            from ._engine.block_plan import plan_blocks
            gmem=plan_blocks(n,d,k,vram,gpu_block_rows,mode[4:])['estimated_vram_bytes']
        if not allowed: reason='not_enabled_by_configuration_or_rule'
        elif mem>ram: reason='estimated_ram_limit'
        elif gmem>vram: reason='estimated_vram_limit'
        else: reason=None
        if reason:
            rejected.append(dict(mode=mode,reason=reason,estimated_ram_bytes=mem,estimated_vram_bytes=gmem));continue
        if manual_threads:
            ts=[int(n_threads)] if n_threads<=max_threads else []
        else: ts=[1] if guard else [t for t in (1,2,4,8) if t<=max_threads]
        for t in ts:
            score=.5*(mode!=preferred)+.2*isgpu+.01*abs(math.log2(t)-(2 if preferred=='dense_cpu' and not guard else 0))
            permitted.append(dict(mode=mode,threads=t,score=score,estimated_ram_bytes=mem,estimated_vram_bytes=gmem))
    if not permitted: raise ResourceLimitError('No configuration meets estimated resource limits (short-time guard never converts).')
    m=min(r['score'] for r in permitted)
    chosen=min((r for r in permitted if r['score']<=m+.005),key=lambda r:(r['mode'].startswith('gpu'),r['mode']!=native,r['mode']=='csr_parallel',r['threads'],r['score']))
    return chosen,permitted,rejected,preferred
