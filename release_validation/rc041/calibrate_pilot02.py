from pathlib import Path
import argparse
import zipfile, pandas as pd,numpy as np,json
# pilot02 only; long path checkpoints, 1T, training MSE (not validation/test).
parser=argparse.ArgumentParser(); parser.add_argument('exports',nargs=3,type=Path); parser.add_argument('--output',type=Path,default=Path('.')); args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
paths=sorted(args.exports)
frames=[]
for p in paths:
 with zipfile.ZipFile(p) as z:
  f=pd.read_csv(z.open('checkpoints.csv'));f['source']=p.name;frames.append(f)
f=pd.concat(frames); records=[]
for key,g in f.groupby(['source','train_sha256','k','seed','init','backend'],sort=False):
 if not g.centers_match.all() or not g.labels_match.all():continue
 g=g.sort_values('budget_ms'); ref=g.iloc[-1]
 if not ref.trained or not np.isfinite(ref.train_mse) or ref.train_mse<0:continue
 a=g[g.trained & g.train_mse.notna()];n,d,k=int(ref.n),int(ref.d),int(ref.k);rho=float(ref.density_actual)
 for policy,eps in [('fast',.05),('balanced',.01),('quality',.001)]:
  q=a[a.train_mse<=ref.train_mse*(1+eps)+1e-12];t=float(q.iloc[0].budget_ms) if len(q) else float(ref.budget_ms)
  records.append(dict(policy=policy,backend=ref.backend,n=n,d=d,k=k,rho=rho,init=ref.init,time=t,horizon=float(ref.budget_ms)))
r=pd.DataFrame(records);out={}
for (b,p),g in r.groupby(['backend','policy']):
 # low capacity ridge log-time model, nonnegative resource scaling via clipped coefficients;
 # training coverage only; no claim of future coverage.
 X=np.column_stack([np.ones(len(g)),np.log(g.n/5000),np.log(g.d/512),np.log(g.k/64),np.log(np.maximum(g.rho,.000001)/.1),g.init.eq('kmeans++').astype(float)]);y=np.log(g.time)
 beta=np.linalg.solve(X.T@X+np.diag([0,5,5,5,5,5]),X.T@y);beta[1:]=np.maximum(beta[1:],0);beta[0]+=np.quantile(y-X@beta,.9)
 out[b+':'+p]=dict(coefficients=beta.tolist(),n=len(g),coverage=float(np.mean(X@beta>=y-1e-12)),min_horizon_ms=float(g.horizon.min()),max_horizon_ms=float(g.horizon.max()))
print(json.dumps(out,indent=2));(args.output/'budget_calibration.json').write_text(json.dumps(out,indent=2));
(args.output/'budget_coefficients.py').write_text('"""Exploratory Pilot 02 training-checkpoint calibration; not a quality guarantee."""\nCOEFFICIENTS = '+repr({k:tuple(v['coefficients']) for k,v in out.items()})+'\n')
