"""Explicit Linux/Colab setup. Third-party libraries installed, never vendored."""
import argparse,sys,os,subprocess,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
ENGINE=ROOT/'benchmarks/engine'
def call(*args):subprocess.run(list(map(str,args)),check=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--env-dir',default='.benchmark_env');p.add_argument('--gpu',action='store_true');p.add_argument('--external',action='store_true');p.add_argument('--allow-faiss-build',action='store_true');p.add_argument('--install-cuda13',action='store_true',help='Opt-in install reference RAPIDS/CuPy for compatible CUDA 13 Linux; preserves torch');a=p.parse_args()
    target=Path(a.env_dir).resolve();target.mkdir(parents=True,exist_ok=True)
    call(sys.executable,'-m','pip','install','-e',ROOT,'pandas','matplotlib','sparsekmeans==0.3.1','python-graphblas')
    cpu=target/'faiss_cpu';cpu.mkdir(exist_ok=True)
    if not list(cpu.glob('faiss*dist-info')):call(sys.executable,'-m','pip','install','--no-deps','--target',cpu,'faiss-cpu==1.16.0')
    env=os.environ.copy();env['PYTHONPATH']=str(cpu);subprocess.run([sys.executable,'-c','import faiss; from faiss.contrib.e_means import NumpyEmeans; assert faiss.__version__=="1.16.0"'],env=env,check=True)
    cfg={'cpu_faiss':str(cpu)}
    if a.gpu:
        # CUDA/PyTorch/cuML/CuPy use the GPU runtime's compatible preinstalled versions.
        if a.install_cuda13:
            call(sys.executable,'-m','pip','install','--extra-index-url','https://pypi.nvidia.com','cuml-cu13==26.6.0','cupy-cuda13x==14.0.1')
        call(sys.executable,'-c','import torch, cupy, cuml; assert torch.cuda.is_available() and cupy.cuda.runtime.getDeviceCount()==1')
        flash=target/'flash';flash.mkdir(exist_ok=True)
        if not list(flash.glob('flash*dist-info')):call(sys.executable,'-m','pip','install','--no-deps','--target',flash,'flash-kmeans==0.3.1')
        sys.path.insert(0,str(ENGINE));from gpu_p2_faiss_deploy import deploy
        dep=deploy(target,target/'faiss_gpu',allow_build=a.allow_faiss_build,install=True)
        if not dep['ok']:raise RuntimeError(f'Faiss GPU setup failed: {dep}')
        cfg.update(faiss_gpu=dep,flash=str(flash))
    if a.external:
        if not shutil.which('Rscript'):
            call('apt-get','update','-qq');call('apt-get','install','-y','-qq','r-base-core')
        call('Rscript','--version')
        if not shutil.which('uv'):call(sys.executable,'-m','pip','install','uv')
        uv=shutil.which('uv');call(uv,'python','install','3.10');venv=target/'ibm_py310'
        if not (venv/'bin/python').exists():call(uv,'venv',venv,'--python','3.10')
        ibm=venv/'bin/python';call(uv,'pip','install','--python',ibm,'--only-binary=:all:','numpy==1.23.5','scipy==1.10.1','scikit-learn==1.2.2','joblib==1.3.2','threadpoolctl==3.2.0')
        call(uv,'pip','install','--python',ibm,'--no-deps','--only-binary=:all:','hartigan-kmeans==0.0.6')
        call(ibm,'-c','from hkmeans import HKMeans; print(HKMeans)');cfg['ibm_python']=str(ibm)
    (target/'paths.json').write_text(json.dumps(cfg,indent=2));print('Setup complete:',target/'paths.json')
if __name__=='__main__':main()
