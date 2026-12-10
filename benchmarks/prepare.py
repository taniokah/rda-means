"""One-thread data preparation and public dataset download; outside fit timing."""
import os
for k in ('RDA_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'engine'))
import numpy as np
from threadpoolctl import threadpool_limits
import rda_datasets as ds
from rda_matched_init_v157 import shared_centers,hash_centers
from gpu_p2_fix4_runtime import atomic_json,sha

def prepare(out,cases,seeds):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        for name in cases:
            if name not in ('mnist_pca96_k64','20news_svd128_k32'):continue
            for seed in seeds:
                p=out/f'{name}_{seed}.npz';j=p.with_suffix('.json')
                if p.exists() and j.exists():
                    ref=json.loads(j.read_text())
                    if ref.get('file_sha256')==sha(p):continue
                X,V,T,k=ds.make_data(name,seed)
                ref={'hashes':{f'{n}_sha256':ds.sha_data(z) for n,z in [('train',X),('val',V),('test',T)]}}
                for kind in ('random','kmeans++'):ref[kind]=hash_centers(shared_centers(X,k,seed,kind))
                tmp=p.with_suffix('.tmp.npz');np.savez(tmp,X=X,V=V,T=T,k=k);tmp.replace(p)
                ref['file_sha256']=sha(p);atomic_json(j,ref)
                print('Prepared',name,seed,flush=True)

def download(cache,scale=False):
    from sklearn.datasets import fetch_openml,fetch_covtype,fetch_20newsgroups,fetch_rcv1
    os.environ['SCIKIT_LEARN_DATA']=str(Path(cache).resolve())
    funcs=[('MNIST',lambda:fetch_openml('mnist_784',version=1,as_frame=False).data.shape),('Covertype',lambda:fetch_covtype().data.shape),('20 Newsgroups',lambda:len(fetch_20newsgroups(subset='all',remove=('headers','footers','quotes')).data))]
    if scale:funcs.append(('RCV1',lambda:fetch_rcv1(shuffle=False).data.shape))
    for name,fn in funcs:print('Downloaded / cached',name,fn(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out');p.add_argument('--cases');p.add_argument('--seeds');p.add_argument('--download');p.add_argument('--scale',action='store_true');a=p.parse_args()
    if a.download:download(a.download,a.scale)
    else:prepare(a.out,json.loads(a.cases),json.loads(a.seeds))
