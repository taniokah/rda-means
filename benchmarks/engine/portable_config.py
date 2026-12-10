"""Hardware policy only; no clustering logic."""
import hashlib,json,re

def select_threads(cores, mode):
    n=len(cores['usable'])
    if n<1: raise ValueError('No usable CPU cores')
    return [t for t in ([1,2] if mode in ('smoke','demo') else [1,2,4,8]) if t<=n]

def emeans_policy(compute_cap):
    major,minor=map(int,compute_cap.strip().split('.'))
    return 'native_fp32' if (major,minor)<(8,0) else 'triton_default'

def emeans_model(policy, Emeans, QuantizedEmeans, d,k,**kwargs):
    if policy=='native_fp32':
        return QuantizedEmeans(d,k,quantizer=None,assignment_backend='native',**kwargs)
    if policy=='triton_default':
        return Emeans(d,k,assignment_backend='triton',**kwargs)
    raise ValueError(f'Unknown e-means policy {policy}')

def run_name(contract):
    gpu=contract.get('gpu'); name=gpu.split(',')[0] if gpu else 'CPU'
    name=re.sub(r'[^A-Za-z0-9]+','_',name).strip('_')[:60] or 'GPU'
    digest=hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return f"rda_v040rc1_{contract['mode']}_{name}_{digest[:16]}"
