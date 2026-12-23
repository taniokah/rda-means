"""Recreate the fixed document splits used in S25."""
import numpy as np,sys,hashlib,os,json
from sklearn.model_selection import train_test_split
from scipy import sparse
from rda_means._engine import rda_datasets as ds
def sha(b): return hashlib.sha256(b).hexdigest()
def save(file,obj):file.write_text(json.dumps(obj,default=int))
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from pathlib import Path
import re,tarfile,zipfile,urllib.request,shutil,unicodedata
home=Path(os.environ.get('S25_DATA','../corpus')).resolve()
cache=Path(os.environ.get('RDA_DOC_CACHE','cache'))
urls={'orig20.tar.gz':('https://raw.githubusercontent.com/colloquial/javabook/master/data/20news-bydate.tar.gz','8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610'),
'reuters.zip':('https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/reuters.zip','9a59a43823f02a6e2777075c989a3dc454e4b6f68e0332ee3c0e8264075b62f5'),
'ldcc-20140209.tar.gz':('https://www.rondhuit.com/download/ldcc-20140209.tar.gz','b17606ed8c670013a3809100a9e6104701baab62cc019abc262111bd2acf1063')}
def resources(names):
    home.mkdir(exist_ok=True,parents=True)
    archives = {'NGtime':'orig20.tar.gz','LD':'ldcc-20140209.tar.gz','Reuters':'reuters.zip'}
    for n in (archives[name] for name in names):
        url,h=urls[n]
        path=home/n
        if not path.exists():urllib.request.urlretrieve(url,path)
        if sha(path.read_bytes())!=h: raise ValueError(f'Invalid digest for {path}')
    if 'NGtime' in names and not list(home.glob('20news-bydate*.pkz')):
        sub=home/'20news_home';sub.mkdir(exist_ok=True)
        shutil.copyfile(home/'orig20.tar.gz',sub/'20news-bydate.tar.gz')
        fetch_20newsgroups(subset='all',data_home=str(home))
def news(part):
    raw=fetch_20newsgroups(subset=part,remove=('headers','footers','quotes'),data_home=str(home),download_if_missing=False)
    return raw.data,raw.target
def ld():
    import fugashi,unidic_lite
    tok=fugashi.Tagger('-d "'+unidic_lite.DICDIR+'"')
    E=[]
    with tarfile.open(home/'ldcc-20140209.tar.gz') as z:
        for f in sorted(z.getnames()):
            if not re.fullmatch(r'text/[^/]+/[^/]+-[0-9]+\.txt',f):continue
            doc=z.extractfile(f).read().decode('utf-8').splitlines()
            article=unicodedata.normalize('NFKC',' '.join(doc[2:]))
            terms=' '.join(w.surface for w in tok(article) if w.feature.pos1 in {'名詞','形容詞','動詞','副詞'} and w.feature.pos2!='数詞')
            E.append((doc[1],f,f.split('/')[1],terms))
    E.sort();assert len(E)==7367
    target=np.unique([e[2] for e in E],return_inverse=True)[1]
    docs=[e[3] for e in E]
    cuts=[int(len(E)*.70),int(len(E)*.85)]
    print('LD boundaries',[(i,E[i][0]) for i in (0,cuts[0]-1,cuts[0],cuts[1]-1,cuts[1],len(E)-1)])
    return docs,target,np.split(np.arange(len(E)),cuts)
def get(n,s):
    if n=='NG70':
        docs,labels=news('all');ids=np.arange(len(docs))
        tr,rest,_,yy=train_test_split(ids,labels,test_size=.3,stratify=labels,random_state=s)
        va,te,_,_=train_test_split(rest,yy,test_size=.5,stratify=yy,random_state=s+1)
        return docs,labels,[tr,va,te]
    if n=='LD':return ld()
    if n=='NGtime':
        a,y=news('train');b,t=news('test')
        assert len(a)==11314 and len(b)==7532
        docs=a+b;labels=np.r_[y,t];itr=len(a)
    elif n=='Reuters':
        with zipfile.ZipFile(home/'reuters.zip') as z:
            cats=[ln.split() for ln in z.read('reuters/cats.txt').decode().splitlines()]
            cats=sorted(cats,key=lambda q:(q[0].startswith('test/'),int(q[0].split('/')[1])))
            docs=[z.read('reuters/'+q[0]).decode('latin1') for q in cats]
            tags=sorted({tag for q in cats for tag in q[1:]})
            labels=np.array([tags.index(q[1]) if len(q)==2 else -1 for q in cats])
            itr=sum(q[0].startswith('training/') for q in cats)
            assert itr==7769 and len(docs)==10788
    else:raise ValueError(n)
    return docs,labels,[np.arange(itr),np.array([],int),np.arange(itr,len(docs))]
def key(n,s):return n+'_'+str(s) if n=='NG70' else n
def build(n,s):
    k=key(n,s);cache.mkdir(exist_ok=True)
    docs,labels,ids=get(n,s)
    cfg=dict(stop_words='english') if n!='LD' else dict(tokenizer=str.split,token_pattern=None)
    tf=TfidfVectorizer(min_df=3,max_features=20000,dtype=np.float64,sublinear_tf=True,**cfg)
    ar=[]
    for j,I in enumerate(ids):
        arr=[docs[i] for i in I]
        a=tf.fit_transform(arr) if j==0 else tf.transform(arr) if len(I) else sparse.csr_matrix((0,ar[0].shape[1]),dtype='d')
        a.sum_duplicates();a.sort_indices();ar.append(a)
        sparse.save_npz(cache/(k+str(j)+'.npz'),a,compressed=False)
    tr,va,te=ids
    norm=lambda x:' '.join(x.casefold().split())
    seen={norm(docs[i]) for i in tr};unique=np.array([norm(docs[i]) not in seen for i in te])
    nonzero=np.diff(ar[2].indptr)>0;clean=nonzero&unique
    y=labels[te];np.savez(cache/(k+'target.npz'),clean=clean,y=y,tr=tr,te=te,va=va)
    info=dict(counts=[len(i) for i in ids],zero=[int((np.diff(a.indptr)==0).sum()) for a in ar],nnz=[a.nnz for a in ar],dim=ar[0].shape[1],testClean=int(clean.sum()),crossDupNonzero=int((~unique&nonzero).sum()),nTagged=int((y>=0).sum()),testCategories=len(set(y[y>=0])),trainCategories=len(set(labels[tr][labels[tr]>=0])),featureHash=sha(json.dumps(tf.vocabulary_,sort_keys=True,default=int).encode()+tf.idf_.tobytes()),hashes=[ds.sha_data(a) for a in ar],idxHashes=[sha(i.tobytes()) for i in ids])
    save(cache/(k+'.json'),info);print(k,info['counts'],info['dim'],info['nnz'],info['zero'],info['testClean'],info['nTagged'],flush=True)
def data(n,s):
    k=key(n,s);info=json.load(open(cache/(k+'.json')))
    mats=[sparse.load_npz(cache/(k+str(j)+'.npz')) for j in range(3)]
    if info['hashes']!=[ds.sha_data(a) for a in mats]: raise ValueError('Invalid TF-IDF digest')
    with np.load(cache/(k+'target.npz')) as r:y,clean=r['y'],r['clean']
    return *mats,32,info,y,clean

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=cache)
    parser.add_argument('--raw',type=Path,default=home)
    parser.add_argument('--datasets',nargs='+',choices=['NGtime','LD','Reuters'], default=['NGtime','Reuters','LD'])
    a = parser.parse_args()
    cache, home = a.cache, a.raw.resolve()
    cache.mkdir(parents=True,exist_ok=True)
    resources(a.datasets)
    for n in a.datasets:
        build(n,None)
