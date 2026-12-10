"""Separate Series B (effective partition means); historical fixed-100 protocol."""
import argparse,json,os
for k in ('RDA_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import rda_external_hartigan_v160 as v
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--cases',required=True);p.add_argument('--seeds',required=True);p.add_argument('--ibm',required=True);g=p.add_mutually_exclusive_group();g.add_argument('--smoke',action='store_true');g.add_argument('--demo',action='store_true');a=p.parse_args();here=Path(__file__).parent
v.run(mode='smoke' if a.smoke or a.demo else 'confirm',root=a.out,datasets=json.loads(a.cases),seeds=json.loads(a.seeds),max_budget_ms=500. if a.smoke else 2000. if a.demo else 60000.,include_official=False,max_iter=100,r_script=here/'run_r_shared.R',ibm_script=here/'run_ibm_shared.py',ibm_python=a.ibm)
