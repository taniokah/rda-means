"""Unified fixed-five benchmark. Series A seed centers; Series B effective partition.
Linux/Colab only. Default sequential workers for isolated performance.
"""
import argparse,os,sys,subprocess,json,hashlib,platform,time,fcntl
from pathlib import Path
from importlib.metadata import distributions
ROOT=Path(__file__).resolve().parent.parent; ENGINE=ROOT/'benchmarks/engine';sys.path.insert(0,str(ENGINE))
# Imports of numerical libraries are confined to subprocesses until aggregation.
from gpu_p2_fix4_runtime import atomic_json,sha,committed,check_contract
from gpu_p2_parallel_runner import choose_cores,run_schedule
from portable_config import select_threads,emeans_policy,run_name
from adaptive_cap_search import POLICY, MAX_TRIAL_WALL_S, MAX_PROBES_PER_BUDGET, TARGET, ACCEPT, MAX_GROWTH
from trial_supervisor import supervise
from demo_profile import DEMO_CASES,DEMO_SEED,DEMO_BUDGETS,DEMO_CAPS,DEMO_POLICY
CPU=('RDA-CPU','RDA-CPU-Parallel','Lloyd','Elkan','Faiss-CPU','e-means-CPU','MiniBatchKMeans','SparseKmeans-Lloyd','SparseKmeans-Elkan')
ABL=('Hartigan-controlled','Hartigan-converged','Hartigan-fullK')
GPU=('Faiss-GPU','e-means-GPU','Flash-KMeans','cuML','RDA-GPU-Index','RDA-GPU-Both','Faiss-GPU-Reuse')
SEEDS=list(range(961501,961506))
THREAD_VARS=('RDA_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')
WRAPPER='import os,sys; os.sched_setaffinity(0,{int(x) for x in sys.argv[1].split(",")}); os.execv(sys.executable,[sys.executable]+sys.argv[2:])'
def registry():
    env=os.environ.copy();env.update({k:'1' for k in THREAD_VARS});env['PYTHONPATH']=str(ENGINE)
    return json.loads(subprocess.check_output([sys.executable,'-c','import rda_datasets as d,json; print(json.dumps([list(d.PILOT),list(d.SCALE)+["gpu_dense_100k","gpu_dense_1m","gpu_csr_1m"]]))'],env=env,text=True).splitlines()[-1])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--auto-run-id',action='store_true',help='Treat --out as runs directory and derive child from full contract');p.add_argument('--env-dir',default='.benchmark_env');p.add_argument('--mode',choices=['smoke','demo','confirm','scale'],default='smoke');p.add_argument('--device',choices=['cpu','gpu','all'],default='cpu');p.add_argument('--threads',nargs='+',type=int,default=None);p.add_argument('--methods',nargs='+',choices=CPU+ABL+GPU);p.add_argument('--datasets',nargs='+');p.add_argument('--cap-search',choices=['adaptive','legacy'],default='adaptive');p.add_argument('--seed-count',type=int,choices=range(1,6),default=5,help='Confirm/scale only; fewer than five is a pilot');p.add_argument('--external',action='store_true');p.add_argument('--parallel-workers',action='store_true');p.add_argument('--max-cpu-jobs',type=int,default=0);p.add_argument('--memory-reserve-gib',type=float,default=2);p.add_argument('--job-memory-gib',type=float,default=6);p.add_argument('--cache',default=str(Path.home()/'scikit_learn_data'));a=p.parse_args()
    out=Path(a.out).resolve()
    cfgpath=Path(a.env_dir).resolve()/'paths.json';cfg=json.loads(cfgpath.read_text()) if cfgpath.exists() else {}
    pilot,scale=registry();cases=a.datasets or (list(DEMO_CASES) if a.mode in ('smoke','demo') else pilot if a.mode=='confirm' else scale)
    valid=list(DEMO_CASES) if a.mode in ('smoke','demo') else pilot if a.mode=='confirm' else scale
    if not set(cases)<=set(valid) or len(set(cases))!=len(cases):raise ValueError('Invalid or duplicate datasets for mode')
    seeds=[DEMO_SEED] if a.mode=='demo' else SEEDS[:1] if a.mode=='smoke' else SEEDS[:a.seed_count]
    adaptive=a.mode in ('confirm','scale') and a.cap_search=='adaptive'
    methods=a.methods or (list(CPU+ABL) if a.device=='cpu' else list(GPU) if a.device=='gpu' else list(CPU+ABL+GPU))
    if len(set(methods))!=len(methods):raise ValueError('Duplicate methods')
    if any(m in GPU for m in methods) and a.device=='cpu' or any(m in CPU+ABL for m in methods) and a.device=='gpu':raise ValueError('Methods conflict with device')
    if a.external and (a.mode=='scale' or not cfg.get('ibm_python')):raise ValueError('Series B needs --external setup; supported smoke/demo/confirm only')
    cores=choose_cores('physical',reserve=1);ts=select_threads(cores,a.mode) if a.threads is None else sorted(set(a.threads))
    if not ts or min(ts)<1 or max(ts)>len(cores['usable']):raise ValueError(f'Available physical cores: {cores["usable"]}; reduce --threads')
    cj=[(m,t) for m in methods if m in CPU+ABL for t in ([1] if m in ABL else ts)];gj=[(m,1) for m in methods if m in GPU]
    if a.external and a.device=='gpu':raise ValueError('Series B requires CPU')
    if any(m.startswith('Faiss') or m.startswith('e-means') for m in methods) and not cfg.get('cpu_faiss') and any(m in ('Faiss-CPU','e-means-CPU','e-means-GPU') for m in methods):raise RuntimeError('Run setup_environment.py first')
    if any(m in ('Faiss-GPU','Faiss-GPU-Reuse') for m in methods) and not cfg.get('faiss_gpu',{}).get('ok'):raise RuntimeError('Run GPU setup first')
    if 'Flash-KMeans' in methods and not cfg.get('flash'):raise RuntimeError('Run GPU setup first')
    source={str(f.relative_to(ROOT)):sha(f) for folder in (ROOT/'benchmarks', ROOT/'src') for f in sorted(folder.rglob('*')) if f.is_file() and f.suffix in ('.py','.R')}
    env0=os.environ.copy();env0.update({k:'1' for k in THREAD_VARS});env0['SCIKIT_LEARN_DATA']=str(Path(a.cache).resolve());env0['CUDA_VISIBLE_DEVICES']='';env0['PYTHONPATH']=os.pathsep.join([str(ENGINE),str(ROOT/'src')])
    package_list=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    target_versions={k:sorted((d.metadata['Name'],d.version) for d in distributions(path=[v])) for k,v in [('cpu_faiss',cfg.get('cpu_faiss')),('flash',cfg.get('flash')),('faiss_gpu',cfg.get('faiss_gpu',{}).get('target'))] if v}
    gpu_info=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version,compute_cap','--format=csv,noheader'],text=True).strip() if gj else None
    policy=emeans_policy(gpu_info.splitlines()[0].rsplit(',',1)[1]) if 'e-means-GPU' in methods else None
    print('CPU threads:',ts,'e-means GPU policy:',policy,flush=True)
    cpu_info=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),None)
    external_env=None
    if a.external:external_env={'R':subprocess.check_output(['Rscript','--version'],stderr=subprocess.STDOUT,text=True),'IBM':subprocess.check_output([cfg['ibm_python'],'-c','import importlib.metadata as m,json;print(json.dumps(sorted((d.metadata["Name"],d.version) for d in m.distributions())))'],text=True)}
    contract=dict(mode=a.mode,cases=cases,seeds=seeds,cpu_jobs=cj,gpu_jobs=gj,cores=cores,parallel=a.parallel_workers,max_cpu_jobs=a.max_cpu_jobs,memory_reserve=a.memory_reserve_gib,job_memory=a.job_memory_gib,cache=env0['SCIKIT_LEARN_DATA'],source=source,packages_sha=hashlib.sha256(package_list.encode()).hexdigest(),target_versions=target_versions,python=sys.version,platform=platform.platform(),cpu=cpu_info,gpu=gpu_info,external=a.external,external_env=external_env,faiss_backend=cfg.get('faiss_gpu',{}).get('backend'),emeans_gpu_policy=policy,protocol='unified_series_a_v2',csr_densify_limit_bytes=512*1024**2)
    contract['cap_search']=dict(name=POLICY if adaptive else 'legacy_v032',active=adaptive,wall_limit_s=MAX_TRIAL_WALL_S if adaptive else None,max_probes_per_budget=MAX_PROBES_PER_BUDGET if adaptive else None,target=TARGET if adaptive else None,accept=ACCEPT if adaptive else None,max_growth=MAX_GROWTH if adaptive else None)
    contract['pilot_subset']=a.mode in ('confirm','scale') and (a.seed_count!=5 or a.datasets is not None or a.methods is not None)
    if a.mode=='demo':
        contract['demo_protocol']=dict(name=DEMO_POLICY,budgets_ms=DEMO_BUDGETS,cap_grid=DEMO_CAPS,refine=0,series_b_max_iter=100,series_b_max_budget_ms=max(DEMO_BUDGETS),research_envelope=False)
        print('DEMO: limited cap grid, descriptive example only; not Confirm.',flush=True)
    contract=json.loads(json.dumps(contract))
    contract_sha=hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    print('CAP SEARCH:',contract['cap_search']['name'],'| seeds:',seeds,'| pilot subset:',contract['pilot_subset'],flush=True)
    if a.auto_run_id:out=out/run_name(contract)
    out.mkdir(parents=True,exist_ok=True)
    print('RUN_DIRECTORY='+str(out),flush=True)
    lock=(out/'.run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_contract(out/'resume_contract.json',contract);(out/'pip_freeze.txt').write_text(package_list)
    for marker in ('BENCHMARK_COMPLETE.json','SERIES_A_AUDIT_PASS.json','SERIES_A_PARTIAL_AUDIT.json','RUN_SUMMARY.json'):(out/marker).unlink(missing_ok=True)
    fixed=out/'fixed_inputs';subprocess.run([sys.executable,str(ROOT/'benchmarks/prepare.py'),'--out',str(fixed),'--cases',json.dumps(cases),'--seeds',json.dumps(seeds)],env=env0,check=True)
    def run_one(m,t,mask,phase):
        job=out/'jobs'/f'{m}_t{t}';job.mkdir(parents=True,exist_ok=True);start=time.monotonic()
        env=env0.copy();env['CUDA_VISIBLE_DEVICES']='0' if phase=='gpu' else '';env['RDA_FIXED_INPUT_DIR']=str(fixed);env['RDA_CASE_FILTER']=json.dumps(cases);env['RDA_UNIFIED_SEEDS']=json.dumps(seeds);env['RDA_DATA_PREP_LOCK']=str(out/'prep.lock');env['RDA_SESSION_ID']=str(time.time_ns());env['RDA_WARMUP_POLICY']='audit';env.pop('RDA_SEED_FILTER',None);env['RDA_CAP_SEARCH']='adaptive' if adaptive else 'legacy';env['RDA_CONTRACT_SHA']=contract_sha
        if m=='e-means-GPU':env['RDA_EMEANS_GPU_POLICY']=policy
        if m in ('Faiss-CPU','e-means-CPU','e-means-GPU'):env['PYTHONPATH']=cfg['cpu_faiss']+os.pathsep+env0['PYTHONPATH']
        if m in ('Faiss-GPU','Faiss-GPU-Reuse'):
            dep=cfg['faiss_gpu'];env['PYTHONPATH']=dep['target']+os.pathsep+env0['PYTHONPATH']
            if dep['backend']=='wheel':env['LD_LIBRARY_PATH']=os.pathsep.join([str(x) for x in (Path(dep['target'])/'nvidia').glob('*/lib')]+[env.get('LD_LIBRARY_PATH','')])
        if m=='Flash-KMeans':env['PYTHONPATH']=cfg['flash']+os.pathsep+env0['PYTHONPATH']
        if all(committed(job,d,s) for d in cases for s in seeds):return dict(method=m,threads=t,success=True,exit_code=0,stage='REUSED',cpus=mask,phase=phase,job_wall_s=0)
        cmd=[sys.executable,'-c',WRAPPER,','.join(map(str,mask)),'-u',str(ENGINE/'gpu_p2_worker.py'),'--method',m,'--threads',str(t),'--mode',a.mode,'--out',str(job),'--allow-densify']
        rc=supervise(cmd,env,job,adaptive=adaptive)
        if rc:
            print('WORKER ERROR',m,t,'exit',rc,flush=True)
            err=job/'ERROR.txt'
            print((err if err.exists() else job/'worker.log').read_text(errors='replace')[-5000:],flush=True)
        ok=rc==0 and all(committed(job,d,s) for d in cases for s in seeds)
        return dict(method=m,threads=t,success=ok,exit_code=rc,stage='COMPLETE' if ok else 'WORKER_ERROR',cpus=mask,phase=phase,job_wall_s=time.monotonic()-start)
    results=run_schedule(cpu_jobs=cj,gpu_jobs=gj,run_one=run_one,run_dir=out,cores=cores,parallel=a.parallel_workers,memory_reserve_gib=a.memory_reserve_gib,job_memory_gib=a.job_memory_gib,max_cpu_jobs=a.max_cpu_jobs,gpu_first=True)
    full=len(results)==len(cj+gj) and all(r['success'] for r in results)
    audit_rc=subprocess.run([sys.executable,str(ROOT/'benchmarks/aggregate.py'),str(out)]+([] if full else ['--partial']),env=env0).returncode
    if not full or audit_rc:
        atomic_json(out/'RUN_SUMMARY.json',dict(status='INCOMPLETE',worker_success=sum(r['success'] for r in results),worker_expected=len(cj+gj),audit_exit_code=audit_rc,series_b_requested=a.external,series_b_executed=False))
        raise SystemExit(1)
    if a.external:subprocess.run([sys.executable,str(ENGINE/'run_external.py'),'--out',str(out/'series_b'),'--cases',json.dumps(cases),'--seeds',json.dumps(seeds),'--ibm',cfg['ibm_python']]+(['--smoke'] if a.mode=='smoke' else ['--demo'] if a.mode=='demo' else []),env=env0,check=True)
    atomic_json(out/'BENCHMARK_COMPLETE.json',dict(series_a_jobs=len(cj+gj)*len(cases)*len(seeds),series_b_requested=a.external,mode=a.mode))
if __name__=='__main__':main()
