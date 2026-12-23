"""Independent membership recomputation adapted from S20/S21."""
import unittest
import numpy as np
from scipy import sparse
from rda_means.paper import solvers as sv
from rda_means.paper.stats import summarize
from rda_means.paper.smart import prepare, run
# independent brute-force reference recomputes centroids from members each move
def check(x,c,seed,cap):
    z=x.toarray() if sparse.issparse(x) else x.astype('d')
    base=prepare(x,c)
    y=base[0].copy();tr=[]
    C,t0,m0,u0=run(base,seed,cap,trace=tr)
    assert np.all(np.bincount(y,minlength=len(c)))
    k=len(c)
    for t,(order,l,s,h,m,u) in enumerate(tr):
        assert np.array_equal(np.sort(order),np.arange(len(z)))
        v=w=0
        for i in order:
            a=y[i];N=np.bincount(y,minlength=k)
            if N[a]==1:continue
            means=np.stack([z[y==j].mean(0) for j in range(k)])
            dist=((z[i]-means)**2).sum(1)
            removal=dist[a]*N[a]/(N[a]-1)
            add=dist*N/(N+1);add[a]=np.inf;b=add.argmin()
            if add[b]<=removal*(3*cap-t)/(2*cap):
                y[i]=b;v+=1;w+=int(add[b]>removal)
        assert np.array_equal(y,l) and (m,u)==(v,w)
        assert np.allclose(s.T,np.stack([z[y==j].sum(0) for j in range(k)]),atol=1e-10)
        assert np.array_equal(h,np.bincount(y,minlength=k))
    assert m==0 or len(tr)==cap
    assert np.allclose(C,np.stack([z[y==j].mean(0) for j in range(k)]))
    return len(tr),m0,u0

def brute(X,t,y,order,k):
    y=y.copy();mov=up=0
    for i in order:
        a=y[i];x=X[i];A=X[y==a]
        if len(A)==1:continue
        def dist(Y):
            if t=='Im':return ((x-Y.mean(axis=0))**2).sum()
            return ((x-Y)**2).sum()
        orig=dist(A)
        out=[dist(np.vstack([X[y==b],x])) if b!=a else orig for b in range(k)]
        b=np.argmin(out)
        if orig-out[b]>1e-12*max(1.,orig,out[b]):
            def ss(Y):return ((Y-Y.mean(axis=0))**2).sum()
            change=ss(X[(y==a)&(np.arange(len(y))!=i)])+ss(np.vstack([X[y==b],x]))-ss(A)-ss(X[y==b])
            up+=int(change>1e-10);mov+=1;y[i]=b
    return y,mov,up

class PaperTest(unittest.TestCase):
    def test_smartigan(self):
        rng=np.random.default_rng(9)
        z=rng.normal(size=(40,8)).astype('f')
        z[rng.random(z.shape)<.3]=0
        for x in (z,sparse.csr_matrix(z,dtype='d')):
            check(x,z[:5].astype('d'),9,8)

    def test_ksums(self):
        rng=np.random.default_rng(107)
        z=rng.normal(size=(38,9)).astype('f')
        z[rng.random(z.shape)<.35]=0
        for x in (z,sparse.csr_matrix(z,dtype='d')):
            for mode,rule in enumerate(('Im','Is')):
                args=sv.ks.prepare(x,z[:4].astype('d'))
                y,s,h,_,xx=args[:5]
                norms=np.bincount(y,weights=xx,minlength=4)
                for _ in range(3):
                    order=rng.permutation(len(y))
                    ref,n,u=brute(z.astype('d'),rule,y,order,4)
                    self.assertEqual(sv.ks.sweep(*args,order,mode,norms),(n,u))
                    np.testing.assert_array_equal(y,ref)
                    np.testing.assert_array_equal(h,np.bincount(y,minlength=4))
                    np.testing.assert_allclose(s.T,[z[y==j].astype('d').sum(0) for j in range(4)])

    def test_deadline(self):
        w=sv.Ledger(0,[5,20])
        w.elapsed=lambda: 10
        w.publish(np.ones((2,1)),'a',{})
        w.elapsed=lambda: 21
        w.publish(np.zeros((2,1)),'b',{})
        self.assertNotIn(5,w.out)
        self.assertEqual(w.out[20][2],'a')
        self.assertFalse(w.out[20][0].flags.writeable)

    def test_scope(self):
        x=sparse.csr_matrix([[-1.,1.],[1.,1.]])
        self.assertEqual(sv.unsupported('RDA-C',x,2),'NONNEGATIVE_CSR_ONLY')
        self.assertIsNone(sv.unsupported('RDA-auto',x,2))
        self.assertEqual(sv.unsupported('Faiss',sparse.csr_matrix((1024,1024)),1),'DENSE_BUFFER_LIMIT')

    def test_stats(self):
        rows=[dict(dataset='X',k=3,seed=i,init='random',budget_ms=5,
            method=m,ready=(i!=7 or m=='RDA-auto'),strict=True,train_mse=v,test_mse=v)
            for i in range(8) for m,v in [('RDA-auto',1),('Smartigan',2)]]
        a,b=summarize(rows)
        self.assertEqual((a['wins'],a['both_ready'],a['median_reduction_pct']),(7,7,50))
        self.assertAlmostEqual(b['p_holm'],.03125)
        with self.assertRaises(ValueError):
            summarize(rows+[rows[0]])
