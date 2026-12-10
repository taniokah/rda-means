"""Isolated Faiss GPU deployment and actual CUDA clustering preflight."""
import os, sys, subprocess, json, shutil, re
from pathlib import Path
PROBE = r"""
import faiss, numpy as np, json
assert faiss.__version__ == '1.16.0', faiss.__version__
assert faiss.get_num_gpus() == 1
faiss.omp_set_num_threads(1)
x=np.random.default_rng(7).normal(size=(256,32)).astype('float32'); c=x[:8].copy()
km=faiss.Kmeans(32,8,niter=2,nredo=1,gpu=True,seed=7,max_points_per_centroid=256)
km.train(x,init_centroids=c)
assert np.isfinite(km.centroids).all() and km.centroids.shape==(8,32)
r=faiss.StandardGpuResources(); idx=faiss.GpuIndexFlatL2(r,32)
for _ in range(2):
    idx.reset(); cl=faiss.Clustering(32,8);cl.niter=2;cl.nredo=1;cl.seed=7;cl.max_points_per_centroid=256
    faiss.copy_array_to_vector(c.ravel(),cl.centroids);cl.train(x,idx)
    assert np.isfinite(faiss.vector_float_to_array(cl.centroids)).all()
print(json.dumps(dict(version=faiss.__version__,module=faiss.__file__,gpu_count=faiss.get_num_gpus(),ordinary=True,reuse=True)))
"""
def deployment_env(target, backend):
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='0';env['PYTHONPATH']=str(target)
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS'):env[k]='1'
    # Source build uses the system toolkit. Wheel dependencies are isolated from CUDA13 libraries.
    if backend=='wheel':
        libs=[str(x) for x in (Path(target)/'nvidia').glob('*/lib') if x.is_dir()]
        env['LD_LIBRARY_PATH']=os.pathsep.join(libs+[env.get('LD_LIBRARY_PATH','')])
    return env

def deploy(run, target, *, allow_build=True, install=True, build_jobs=4):
    run=Path(run);target=Path(target);target.mkdir(parents=True,exist_ok=True); history=[]
    def report(**kw):
        data=dict(history=history,**kw);(run/'faiss_gpu_deployment.json').write_text(json.dumps(data,indent=2));return data
    def cmd(label,argv,env=None,cwd=None):
        print('Faiss GPU:',label,flush=True)
        with (run/'faiss_gpu_deployment.log').open('a') as f:
            f.write('\n'+label+' '+repr(list(map(str,argv)))+'\n');f.flush()
            rc=subprocess.run(list(map(str,argv)),env=env,cwd=cwd,stdout=f,stderr=subprocess.STDOUT).returncode
        history.append(dict(step=label,exit_code=rc));report(ok=False,stage=label);return rc
    def probe(where,backend):
        return cmd('actual GPU Kmeans + reuse probe ('+backend+')',[sys.executable,'-c',PROBE],env=deployment_env(where,backend))==0
    if install:
        # Pin official wheel AND isolate its actual dependency versions in the target.
        rc=cmd('official wheel',[sys.executable,'-m','pip','install','--only-binary=:all:','--target',target,'faiss-gpu==1.16.0','nvidia-cuda-runtime-cu12>=12.6,<13','nvidia-cublas-cu12>=12.6,<13','nvidia-curand-cu12>=10,<11','numpy=='+__import__('numpy').__version__])
    else: rc=0
    if rc==0 and probe(target,'wheel'):return report(ok=True,backend='wheel',target=str(target),version='1.16.0')
    if not allow_build or not install:return report(ok=False,backend='none',reason='wheel probe failed; see log')
    try:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader'],text=True).strip().splitlines()[0]
        assert re.fullmatch(r'\d+\.\d+',raw),raw
        arch=raw.replace('.','')
        nvcc=shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc'
        if not Path(nvcc).exists():raise RuntimeError('CUDA toolkit/nvcc missing')
        toolkit=Path(nvcc).resolve().parent.parent
        supported=subprocess.check_output([nvcc,'--list-gpu-code'],text=True)
        if 'sm_'+arch not in supported.split():raise RuntimeError('nvcc does not support sm_'+arch+'; use toolkit with native support')
        for tool in ('git','cmake','swig'):
            if not shutil.which(tool):raise RuntimeError(tool+' missing')
        repo=run/'faiss_build_src';build=run/'faiss_build';dst=run/'faiss_gpu_native';dst.mkdir(exist_ok=True)
        if cmd('clone official tag',['git','clone','--depth','1','--branch','v1.16.0','https://github.com/facebookresearch/faiss.git',repo]):raise RuntimeError('clone failed')
        commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        if cmd('cmake configure',['cmake','-S',repo,'-B',build,'-DFAISS_ENABLE_GPU=ON','-DFAISS_ENABLE_CUVS=OFF','-DFAISS_ENABLE_PYTHON=ON','-DFAISS_ENABLE_C_API=OFF','-DBUILD_TESTING=OFF','-DBUILD_SHARED_LIBS=OFF','-DCMAKE_BUILD_TYPE=Release','-DFAISS_OPT_LEVEL=generic','-DCMAKE_CUDA_ARCHITECTURES='+arch,'-DCMAKE_CUDA_COMPILER='+nvcc,'-DCUDAToolkit_ROOT='+str(toolkit),'-DPython_EXECUTABLE='+sys.executable,'-DPython3_EXECUTABLE='+sys.executable]):raise RuntimeError('configure failed')
        if cmd('compile official GPU + Python',['cmake','--build',build,'--target','swigfaiss','--parallel',str(build_jobs)]):raise RuntimeError('compile failed')
        if cmd('install source build',[sys.executable,'-m','pip','install','--no-deps','--no-build-isolation','--target',dst,'.'],cwd=build/'faiss/python'):raise RuntimeError('Python install failed')
        if not probe(dst,'source'):raise RuntimeError('native GPU probe failed')
        return report(ok=True,backend='source',target=str(dst),version='1.16.0',compute_capability=raw,commit=commit,toolkit=str(toolkit))
    except Exception as e:
        return report(ok=False,backend='none',reason=repr(e))
