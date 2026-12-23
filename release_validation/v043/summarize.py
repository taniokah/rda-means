"""Reconstruct the heuristic from paired S30 and S35 rows without pooling times."""
from pathlib import Path
from statistics import median, geometric_mean
import csv,sys,itertools
def analyze(name, file):
    rows=list(csv.DictReader(open(file)))
    assert len(rows)==432
    for k in [32,64,128,256,512,1024]:
        row={'study':name,'k':k,'choice':'packed' if k>=128 else 'linked'}
        for corpus in ['NGtime','Reuters','LD']:
            ratios=[]
            for s in range(989101,989113):
                sub=[t for t in rows if t['data']==corpus and int(t['seed'])==s and int(t['k'])==k]
                assert len(sub)==2 and {t['init'] for t in sub}=={'random','kmeans++'}
                ratios.append(geometric_mean(float(t['I_ms'])/float(t['C_ms']) for t in sub))
            row[corpus]=round(median(ratios),6)
        yield row
if __name__=='__main__':
    result=list(analyze('S30',sys.argv[1]))+list(analyze('S35',sys.argv[2]))
    with open('index_ratios.csv','w') as o:
        w=csv.DictWriter(o,fieldnames=result[0])
        w.writeheader();w.writerows(result)
