"""Fix4 benchmark infrastructure; no changes to clustering algorithms."""
import os, json, hashlib, time, platform, subprocess
from pathlib import Path


def atomic_json(path, obj):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2,default=str); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def committed(out,name,seed):
    out=Path(out); stem=f'{name}_{seed}'; marker=out/(stem+'_commit.json')
    try:
        obj=json.loads(marker.read_text()); files=obj['files']
        if obj['case']!=name or obj['seed']!=seed or stem+'.csv' not in files:return False
        return all((out/f).is_file() and sha(out/f)==h for f,h in files.items())
    except (OSError,ValueError,KeyError,TypeError):return False


def commit(out,name,seed):
    out=Path(out); stem=f'{name}_{seed}'; files=[out/(stem+'.csv')]
    files.extend(p for p in [out/(stem+'_profile.json'),out/(stem+'_cap_audit.json'),out/(stem+'_resource.json')] if p.exists())
    atomic_json(out/(stem+'_commit.json'),dict(case=name,seed=seed,files={p.name:sha(p) for p in files}))


def machine_fingerprint():
    # Exclude volatile GPU memory usage, UUID and process IDs; record CPU model/topology and exact software in run contract.
    cpu={}
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        if ':' in line:
            k,v=map(str.strip,line.split(':',1))
            if k in ('vendor_id','model name','cpu family','model','stepping','microcode','flags'):cpu[k]=v
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version,compute_cap','--format=csv,noheader'],text=True).strip()
    return dict(cpu=cpu,gpu=gpu,python=platform.python_version(),kernel=platform.release())


def check_contract(path, contract):
    path=Path(path)
    if path.exists():
        old=json.loads(path.read_text())
        if old!=contract:
            diffs=[k for k in set(old)|set(contract) if old.get(k)!=contract.get(k)]
            raise RuntimeError('Resume contract mismatch: '+', '.join(sorted(diffs))+'; use a NEW RUN_ID, do not mix results.')
    else:atomic_json(path,contract)


class TritonAudit:
    """Detect cache misses (including in-process specialization), use legacy exact warmup on unknown APIs.
    Self-test checks that first launch is seen and second identical launch is not.
    This is not proof that other libraries never lazily initialize.
    """
    def __init__(self):
        self.events=0; self.active=False; self.reason='not initialized';self.runtime=None;self.old=None
        try:
            import triton, torch
            from triton import knobs
            from gpu_p2_fix4_triton_probe import audit_kernel
            self.runtime=knobs.runtime;self.old=self.runtime.jit_cache_hook
            if self.old is not None:raise RuntimeError('another JIT hook is already installed')
            def hook(*args,**kwargs):
                self.events+=1
                return False
            self.runtime.jit_cache_hook=hook
            x=torch.zeros(16,device='cuda',dtype=torch.float32)
            b=self.events; audit_kernel[(1,)](x,16,TAG=173);torch.cuda.synchronize(); c=self.events
            audit_kernel[(1,)](x,16,TAG=173);torch.cuda.synchronize()
            if not c>b or self.events!=c:raise RuntimeError('Triton cache hook self-test failed')
            self.active=True;self.reason='cache hook self-test passed'
        except Exception as e:
            self.reason=repr(e)
            if self.runtime is not None:
                self.runtime.jit_cache_hook=self.old

    def measured(self, call):
        # On a new specialization, discard contaminated timing and repeat after warming.
        # Fallback retains Fix3 protocol, not an unaudited fast path.
        discarded=[]
        if not self.active:
            warm=call();discarded.append(float(warm[1])); result=call()
            return result,dict(warmup_policy='exact_fallback',exact_recipe_warmup_ms=sum(discarded),jit_cache_misses=None,discarded_attempts=len(discarded))
        misses=0
        for _ in range(4):
            b=self.events; result=call(); n=self.events-b; misses+=n
            if n==0:
                return result,dict(warmup_policy='jit_cache_audited',exact_recipe_warmup_ms=sum(discarded),jit_cache_misses=misses,discarded_attempts=len(discarded))
            discarded.append(float(result[1]))
        raise RuntimeError('Triton specialization did not stabilize after four fits; no contaminated timing accepted')
