"""Run with a 0.4.3 installation and the original S30 matrices."""
import csv,sys,hashlib
from pathlib import Path
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
from rda_means._engine.rda_v154_init_shared import sparse_fit_path
if __name__=='__main__':
    with threadpool_limits(1), Path(__file__).with_name('document_parity.csv').open() as fh:
        for row in csv.DictReader(fh):
            x=sparse.load_npz(Path(sys.argv[1])/(row['corpus']+'0.npz'))
            report={}
            runs,log=sparse_fit_path(x,int(row['k']),int(row['seed']),(120000.,),
                    start_kind='random_points',greedy_epochs=3,anneal=True,
                    max_reheats=1,csr_index='auto',index_report=report)
            s=runs[120000.]
            assert log['reheats']==1 and s['ready']
            assert report['selected_csr_index']==row['index']
            assert log['greedy_moves']==int(row['greedy_moves'])
            assert s['assigned_sse']==float(row['sse'])
            assert hashlib.sha256(np.ascontiguousarray(s['centers'])).hexdigest()==row['sha256']
            print(row['corpus'],row['k'],'OK')
