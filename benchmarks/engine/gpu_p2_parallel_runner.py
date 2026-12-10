"""Fix3 worker scheduler: disjoint CPU masks, conservative memory admission, one GPU at a time."""
import os, sys, json, time, subprocess, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

GIB=1024**3
def atomic_json(path, data):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2)); tmp.replace(path)

def parse_cpulist(s):
    out=set()
    for part in s.strip().split(','):
        if not part:continue
        if '-' in part:
            a,b=map(int,part.split('-'));out.update(range(a,b+1))
        else:out.add(int(part))
    return out

def cpu_groups(allowed):
    allowed=set(allowed); groups={}
    for cpu in sorted(allowed):
        try: group=tuple(sorted(parse_cpulist(Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text()) & allowed))
        except (OSError,ValueError):return None
        if cpu not in group:return None
        groups[group]=None
    result=sorted(groups,key=lambda x:x[0]); flat=[c for g in result for c in g]
    return result if len(flat)==len(set(flat)) and set(flat)==allowed else None

def cgroup_dirs():
    # cgroup v2, with common container fallback; also inspect ancestors.
    root=Path('/sys/fs/cgroup'); rel=''
    try:
        rel=next(line.split(':',2)[2] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
    except (OSError,StopIteration,IndexError):pass
    d=root/rel.lstrip('/'); out=[]
    while d==root or root in d.parents:
        if d.exists():out.append(d)
        if d==root:break
        d=d.parent
    return out or [root]

def cpu_quota():
    values=[]
    for d in cgroup_dirs():
        try:
            q,p=(d/'cpu.max').read_text().split()
            if q!='max':values.append(int(q)/int(p))
        except (OSError,ValueError,ZeroDivisionError):pass
    return min(values) if values else None

def memory_available():
    host=None
    for ln in Path('/proc/meminfo').read_text().splitlines():
        if ln.startswith('MemAvailable:'):host=int(ln.split()[1])*1024;break
    if host is None:raise RuntimeError('MemAvailable unavailable; cannot admit parallel jobs')
    limits=[host]
    for d in cgroup_dirs():
        try:
            limit=(d/'memory.max').read_text().strip()
            if limit!='max':limits.append(max(0,int(limit)-int((d/'memory.current').read_text())))
        except (OSError,ValueError):pass
    # Common cgroup v1 layout (if present).
    try:
        d=Path('/sys/fs/cgroup/memory'); limit=int((d/'memory.limit_in_bytes').read_text());cur=int((d/'memory.usage_in_bytes').read_text())
        limits.append(max(0,limit-cur))
    except (OSError,ValueError):pass
    return min(limits)

def choose_cores(policy='physical', reserve=2):
    allowed=sorted(os.sched_getaffinity(0));groups=cpu_groups(allowed);quota=cpu_quota()
    if policy not in ('physical','logical'):raise ValueError(policy)
    if policy=='physical' and groups is None:
        # Topology unknown: no claims of physical separation. Fail closed to serial.
        selected=allowed[:1]; topology_known=False
    else:
        selected=[g[0] for g in groups] if policy=='physical' else allowed[:];topology_known=groups is not None
    if quota is not None:selected=selected[:max(1,math.floor(quota))]
    # Reserve capacity without making a small runtime unusable.
    actual_reserve=min(reserve,max(0,len(selected)-1));reserved=selected[-actual_reserve:] if actual_reserve else []
    usable=selected[:-actual_reserve] if actual_reserve else selected
    return dict(allowed=allowed,groups=groups,quota=quota,policy=policy,topology_known=topology_known,usable=usable,reserved=reserved)

def run_schedule(*, cpu_jobs,gpu_jobs,run_one,run_dir,cores,parallel=True,memory_reserve_gib=8,job_memory_gib=6,max_cpu_jobs=0,gpu_first=True,job_memory_by_method=None):
    """run_one(method, threads, core_ids, kind) -> status dict. CPU and GPU phases do not overlap."""
    run_dir=Path(run_dir); usable=list(cores['usable']); statuses=[]; schedule=[]
    reserve=int(memory_reserve_gib*GIB); estimate=int(job_memory_gib*GIB)
    def mem(m):return int((job_memory_by_method or {}).get(m,job_memory_gib)*GIB)
    if estimate<=0 or reserve<0 or any(mem(m)<=0 for m,t in cpu_jobs+gpu_jobs):raise ValueError('Memory budget must be positive')
    if not usable:raise RuntimeError('No usable CPU')
    budget=max(0,memory_available()-reserve)
    def finish(status):
        statuses.append(status);atomic_json(run_dir/'job_status.json',statuses)
        print('PASS' if status['success'] else 'FAILED',status['method'],status['threads'],flush=True)
    def event(kind, m,t,mask,phase):
        schedule.append(dict(event=kind,method=m,threads=t,cpus=mask,phase=phase,reservation_bytes=mem(m),monotonic_s=time.monotonic(),wall_time=time.time(),mem_available_bytes=memory_available()))
        atomic_json(run_dir/'schedule_events.json',schedule)
    def safe_run(m,t,mask,kind):
        try:return run_one(m,t,mask,kind)
        except Exception as e:
            import traceback
            folder=run_dir/'jobs'/f'{m}_t{t}';folder.mkdir(parents=True,exist_ok=True);(folder/'SCHEDULER_ERROR.txt').write_text(traceback.format_exc())
            return dict(method=m,threads=t,exit_code=-1,success=False,stage='SCHEDULER_ERROR',error=repr(e),cpus=mask)
    def gpu_phase():
        for m,t in gpu_jobs:
            if t>len(usable):raise RuntimeError('Insufficient host CPUs for GPU worker')
            if memory_available()<reserve+mem(m):raise RuntimeError(f'Insufficient host RAM for GPU worker {m}; reservation {mem(m)/GIB:g} GiB')
            mask=usable[:t];event('START',m,t,mask,'gpu');print('RUN',m,t,'GPU exclusive; CPUs',mask,flush=True)
            status=safe_run(m,t,mask,'gpu');event('END',m,t,mask,'gpu');finish(status)
    if gpu_first:gpu_phase()
    pending=sorted(cpu_jobs,key=lambda x:-x[1]) if parallel else list(cpu_jobs)
    active={}; free=set(usable)
    if pending and min(mem(m) for m,t in pending)>budget:raise RuntimeError(f'Available memory after reserve {budget/GIB:.2f} GiB < job reservation {job_memory_gib} GiB; adjust only after verifying peak RSS')
    with ThreadPoolExecutor(max_workers=max(1,min(len(pending),len(usable))) if parallel else 1) as pool:
        while pending or active:
            launched=False
            while pending:
                if (not parallel and active) or (max_cpu_jobs and len(active)>=max_cpu_jobs):break
                reserved_active=sum(mem(m) for m,t,mask in active.values())
                available=memory_available()
                i=next((i for i,(m,t) in enumerate(pending) if t<=len(free) and reserved_active+mem(m)<=budget and available>=reserve+mem(m)),None)
                if i is None:break
                m,t=pending.pop(i);mask=sorted(free)[:t];free.difference_update(mask)
                event('START',m,t,mask,'cpu');print('RUN',m,t,'CPUs',mask,flush=True)
                f=pool.submit(safe_run,m,t,mask,'cpu');active[f]=(m,t,mask);launched=True
            if active:
                done,_=wait(tuple(active),return_when=FIRST_COMPLETED,timeout=1 if launched else 5)
                for f in done:
                    m,t,mask=active.pop(f);free.update(mask);event('END',m,t,mask,'cpu');finish(f.result())
            elif pending:
                raise RuntimeError('Cannot admit remaining CPU jobs: insufficient memory or CPU slots; inspect schedule and configuration')
    if not gpu_first:gpu_phase()
    return statuses
