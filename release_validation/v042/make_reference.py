"""Generate CPU fingerprints. No GPU or downloaded data is required."""
import auto_blocks as a
from concurrent.futures import ProcessPoolExecutor
import argparse
def reference(job):
    data,C,meta=a.setup(job)
    with a.b.execution_context(1):
        dt,c,ev=a.b.fixed(data[0],C,job[3],None,20)
    return dict(**meta,**a.fingerprint(c,ev))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--out',type=a.Path,default=a.HERE/'cpu_reference.csv')
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(reference,a.jobs(False)))
    a.b.write_csv(args.out,rows)
    print(len(rows),'CPU reference groups')
