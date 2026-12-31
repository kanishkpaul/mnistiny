import sys,json;
from gsearch import *
F,Y=train();s=G(F,Y);seed=int(sys.argv[1]);secs=float(sys.argv[2]);rng=np.random.default_rng(seed);T=time.time();P={};k=0
while time.time()-T<secs:
    c=s.run(steps=int(rng.choice([1500,2500])),R=8,B=4096,t=np.exp(rng.uniform(np.log(1.2),np.log(3),8)),t0=float(np.exp(rng.uniform(np.log(5e-4),np.log(2e-3)))),t1=3e-5,g0=float(rng.choice([.3,.6])),g1=float(rng.choice([.4,1.])),l0=float(rng.choice([0,.15,.3])),ramp=.65,lr=.1,seed=int(rng.integers(1<<30)));a=s.accs(c);k+=1
    for i in np.argsort(-a)[:3]:
        if a[i]<57400: continue
        q,w=s.descend(c[i],secs=2.5,top=160);P[bytes(prog(w)).hex()]=int(q)
    if k%8==0: v=sorted(P.values())[::-1];print(round(time.time()-T),k,len(P),v[:8],sum(x>=57600 for x in v),flush=True)
    json.dump(P,open(f'pool{seed}.json','w'))
