import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def make_data(name,seed):
    if name=='digits_k16':
        z=load_digits();x=np.asarray(z.data,np.float32)/16.
        xx,tt,yy,yt=train_test_split(x,z.target,test_size=.15,random_state=seed,stratify=z.target)
        tr,va,_,_=train_test_split(xx,yy,test_size=.15/.85,random_state=seed+1,stratify=yy)
        return np.ascontiguousarray(tr),np.ascontiguousarray(va),np.ascontiguousarray(tt),16
    specs={'gauss_n5000_d96_k64':(5000,96,64),
           'gauss_n1200_d128_k32':(1200,128,32),
           'gauss_n10000_d96_k256':(10000,96,256)}
    if name not in specs:raise ValueError(name)
    n,d,k=specs[name];rg=np.random.default_rng(seed+9127)
    nv=max(100,n//4)
    components=max(10,int(1.35*k))
    mu=rg.normal(0,1.2*np.sqrt(32/d),(components,d))
    w=rg.dirichlet(np.full(components,3.))
    labs=rg.choice(components,size=n+2*nv,p=w)
    arr=(mu[labs]+rg.normal(0,1.05,(n+2*nv,d))).astype(np.float32)
    return np.ascontiguousarray(arr[:n]),np.ascontiguousarray(arr[n:n+nv]),np.ascontiguousarray(arr[n+nv:]),k

