"""many shapes / seeds in one process. scan.py 'list of (nf,lens,kwargs)' : keeps the best few of each in pool.jsonl"""
import sys,json;sys.path[:0]=['.','../lambda-m']
from sol2 import *;from lm import images
Y=images('train')[1];FE=sys.argv[3];Q=np.load('F6.npy' if FE=='OLD' else FE+'.npy',mmap_mode='r').reshape(-1,60000,6,6,4);sd=Q[0,:,:5,:5].std();G={};NC=int(sys.argv[2]);CB=93 if FE=="OLD" else 89;y=np.tile(Y,NC)
for nf,lens,kw in eval(sys.argv[1]):
    if nf not in G: G={nf:np.ascontiguousarray(Q[:NC,:,:nf,:nf]).reshape(NC*60000,-1)/sd}
    kw=dict(kw);cl=kw.pop('cl',4);K=kw.pop('K',10);kw={**dict(steps=6000,R=4,B=1024,lr=.1,wd=.1,wd1=.01,lam0=0.,lamf=.8,t0=1e-6,t1=1e-3,seed=1),**kw};T=time.time();n=Net(lens,G[nf],y,C=book(K));w,_=n.train(poolix=np.concatenate([np.arange(60000)]*cl+[np.arange(len(y))]),**kw)
    a,d=n.acc(w,0,60000)/600,n.acc(w,60000,60000*7)/3600;o=np.argsort(-a-d/2);CUT=np.cumsum(lens)[:-1]
    print(FE,n.L+CB+len(lens),'bytes',nf,lens,{k:v for k,v in kw.items() if k in('steps','seed','B','lr','lam0','lamf','wd','wd1','t1')},'cl',cl,'K',K,'| clean',np.round(a[o],2),'mean %.3f dist %.3f'%(a.mean(),d.mean()),round(time.time()-T),'s',flush=True)
    for j in o[:8]: open('pool.jsonl','a').write(json.dumps(dict(fe=FE,bytes=n.L+CB+len(lens),nf=nf,K=K,lens=lens,seed=kw['seed'],steps=kw['steps'],clean=float(a[j]),dist=float(d[j]),ch=[v.tolist() for v in np.split(w[j],CUT)]))+'\n')
