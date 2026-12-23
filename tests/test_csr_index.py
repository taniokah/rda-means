"""CPU-only CSR layout tests, runnable with unittest or pytest."""
import json
import pickle
import unittest

import numpy as np
from scipy import sparse

from rda_means import RDAMeans, BudgetExceededError, ResourceLimitError
from rda_means._engine.packed_postings import select_index
from rda_means._engine.rda_v154_init_shared import sparse_fit_path


def data():
    X = sparse.random(360, 120, density=.045, format='csr', random_state=993501)
    X.data[:5] = 0.
    return X


class IndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X = data()
        for mode in ('packed', 'linked'):
            sparse_fit_path(X, 16, 4, (120000.,), max_reheats=1, csr_index=mode)

    def test_threshold(self):
        for k in (32, 64, 127, 128, 129, 256, 512, 1024):
            for a in (np.array([]), np.array([0.,1.])):
                self.assertEqual(select_index('auto', k, a)[0],
                                 'packed' if k >= 128 else 'linked')

    def test_exact_full_paths(self):
        for X in (data(), sparse.csr_matrix((150,14)), sparse.eye(150,format='csr')):
            for init in ('random_points','kmeans++','partition'):
                for k in (32,128):
                    args = dict(start_kind=init, max_reheats=2, block=43)
                    runs = []
                    for mode in ('linked','packed','auto'):
                        info = {}
                        ans, log = sparse_fit_path(X,k,993502,(120000.,),
                            csr_index=mode, index_report=info, **args)
                        expected = ('linked' if k < 128 else 'packed') if mode=='auto' else mode
                        self.assertEqual(info['selected_csr_index'], expected)
                        self.assertEqual(log['reheats'],2)
                        s = ans[120000.]
                        self.assertTrue(s['ready'])
                        runs.append((s['centers'].tobytes(), s['assigned_sse'], log['greedy_moves']))
                    self.assertTrue(runs[0]==runs[1]==runs[2])

    def test_public_options(self):
        X = data()
        before = X.copy()
        for k, req, choice in ((127,'auto','linked'), (128,'auto','packed'),
                               (128,'linked','linked'), (32,'packed','packed')):
            for backend in ('native','csr','auto'):
                m = RDAMeans(k, init='random', backend=backend, csr_index=req,
                             warmup=False, time_budget_ms=500)
                m.fit(X,checkpoints=(100,500))
                self.assertEqual(m.selected_backend_,'csr')
                self.assertEqual(m.selected_csr_index_,choice)
                report = m.get_execution_report()
                self.assertEqual(report['requested_csr_index'],req)
                self.assertEqual(report['selected_csr_index'],choice)
                self.assertTrue(report['csr_index_reason'])
                json.dumps(report)
                self.assertTrue(all(not s['ready'] or s['time_ms'] <= b+1.e-7
                                    for b,s in m.checkpoints_.items()))
                m2 = pickle.loads(pickle.dumps(m))
                np.testing.assert_array_equal(m.labels_,m2.predict(X))
        self.assertEqual((X!=before).nnz,0)

    def test_signed_and_failure_report(self):
        X = data()
        X.data[-1] = -1.
        m = RDAMeans(128, init='random', warmup=False, time_budget_ms=500).fit(X)
        self.assertEqual(m.selected_csr_index_,'linked')
        m.csr_index='packed'
        with self.assertRaisesRegex(ValueError,'nonnegative'):
            m.fit(X)
        self.assertIsNone(m.selected_csr_index_)
        self.assertFalse(hasattr(m,'cluster_centers_'))

    def test_invalid_controls(self):
        X=data()
        for req in ('bad',None,1):
            with self.assertRaisesRegex(ValueError,'csr_index'):
                RDAMeans(8,csr_index=req).fit(X)
        with self.assertRaisesRegex(ValueError,'CSR backend'):
            RDAMeans(8,csr_index='packed').fit(X.toarray())
        with self.assertRaisesRegex(ValueError,'native CPU'):
            RDAMeans(8,csr_index='packed',parallel_mode='indexed').fit(X)

    def test_dense_default(self):
        X = data().toarray()
        m = RDAMeans(8,init='random',warmup=True,time_budget_ms=500).fit(X)
        self.assertIsNone(m.selected_csr_index_)
        np.testing.assert_array_equal(m.predict(X),m.labels_)

    def test_indexed_cpu(self):
        m=RDAMeans(128,init='random',parallel_mode='indexed',time_budget_ms=500,
                   warmup=True).fit(data())
        self.assertEqual(m.selected_csr_index_,'linked')
        self.assertGreater(m.parallel_profile_['parallel_index_calls'],0)

    def test_limits(self):
        m=RDAMeans(128,time_budget_ms=.00001,warmup=False,init='random')
        with self.assertRaises(BudgetExceededError):
            m.fit(data())
        self.assertEqual(m.get_execution_report()['selected_csr_index'],'packed')
        with self.assertRaises(ResourceLimitError):
            RDAMeans(128,backend='csr',max_memory_mb=.001).fit(data())


if __name__=='__main__':
    unittest.main()
