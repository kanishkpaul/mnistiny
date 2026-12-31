"""Which train-only statistic best predicts accuracy on unseen images? Split-half check over the near-best pool. No test data."""
import numpy as np, lib, sys
n=int(sys.argv[1]); K=int(sys.argv[2]); R=np.loadtxt(lib.W+f'pool{n}.txt',dtype=int); R=R[np.argsort(-R[:,0],kind='stable')]
print(n,'pool',len(R),'expanded',R[:,1].sum(),'max',R[0,0]/600,'k-th',R[min(K,len(R))-1,0]/600)
R=R[:K]; B=R[:,2:]; u=np.unique(B); c,M,nf=lib.load()
F=np.fromfile(lib.W+'F.f32','<f4').reshape(-1,nf); y=np.fromfile(lib.W+'train.lab','u1'); w,b=lib.weights(u)
S=(F@w.T.astype('f4')+b.astype('f4')); del F; ix=np.searchsorted(u,B); I=np.arange(60000)
temps=[.5,1,2,4,8]; C=np.zeros((len(B),60000),bool); P=np.zeros((len(temps),len(B),60000),'f2')
sd=None
for i,r in enumerate(ix):
    s=S[:,r]; own=s[I,y]; q=s.copy(); q[I,y]=-1e9; m=own-q.max(1); sd=sd or m.std(); C[i]=m>0
    for t,T in enumerate(temps): P[t,i]=1/(1+np.exp(-np.clip(m/sd*T*5,-30,30)))
np.savez(lib.W+f'crit{n}.npz',B=B,g=R[:,0],P=P.astype('f4').mean(2))
rng=np.random.default_rng(0); out=[]
for _ in range(12):
    h=rng.permutation(60000)<30000; a=C[:,h].mean(1); v=C[:,~h].mean(1); row=[np.corrcoef(a,v)[0,1]]
    top=lambda z:(v[np.argsort(-z)[:10]].mean()-v.mean())*100
    row+=[top(a)]
    for t in range(len(temps)): z=P[t][:,h].astype('f4').mean(1); row+=[np.corrcoef(z,v)[0,1],top(z)]
    out.append(row)
print('corr/top10 gain: 0-1, then temps',temps); print(np.round(np.mean(out,0),3).reshape(-1,2))
