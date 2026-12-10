"""Checksummed per-trial records, scoped to an immutable runner contract."""
import hashlib,json,time
from pathlib import Path
from gpu_p2_fix4_runtime import atomic_json


def scalar(x):
    try: return x.item()
    except (AttributeError,ValueError,TypeError): return str(x)

def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),default=scalar)
def digest(x): return hashlib.sha256(canonical(x).encode()).hexdigest()

class TrialStore:
    def __init__(self, root, identity):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.identity=json.loads(canonical(identity));self.key=digest(self.identity)
    def path(self, cap): return self.root/(self.key+'_'+format(float(cap),'.12g')+'.json')
    def load(self, cap):
        p=self.path(cap)
        if not p.exists():return None
        z=json.loads(p.read_text());payload=z['payload']
        if digest(payload)!=z['sha256'] or payload['identity']!=self.identity or payload['cap']!=cap:
            raise RuntimeError('Trial checkpoint integrity mismatch: '+str(p))
        return payload
    def save(self, cap, timing, rows):
        payload=json.loads(canonical(dict(identity=self.identity,cap=cap,timing=timing,rows=rows)))
        atomic_json(self.path(cap),dict(payload=payload,sha256=digest(payload)))
    def start(self, active, cap):
        atomic_json(active,dict(identity=self.identity,cap=cap,root=str(self.root.resolve()),start_monotonic=time.monotonic()))
