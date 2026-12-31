"""many fast ramped anneals with small batches, polish the best. usage: many.py secs seed total [waves]"""
import sys,json,os
from pbits import *;from flips import *;from pre import *
secs,seed,tot=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]);nw=sys.argv[4] if len(sys.argv)>4 else '5'
X,Y=load();pre=f"Z+Ɲ${os.environ.get('PASSES','7')}¡½µ_ƝæịI²µ";tb=f'⁹×þ{nw}÷⁵ÆS';L=nbits(pre,tb,tot)+1;sp=int(sys.argv[5]) if len(sys.argv)>5 else 0;rows=[min(sp,L-sp*c) for c in range(10)] if sp else None;assert not sp or (min(rows)>0 and sum(rows)==L),rows;F=pfeats(X,pre,tb,max(rows) if sp else -(-L//10));P=PBits(F,Y,L,rows);Q=Flip(F,Y,L,rows);rng=np.random.default_rng(seed);T=time.time();seen={};pol={};st={};n=0;lt=secs/6
while time.time()-T<secs:
    B=int(rng.choice([128,256,512,1024]));S=int(rng.choice([1500,2500,4000]));lr=float(rng.choice([.2,.3,.4]));g0=float(rng.choice([.02,.5]));t0=float(rng.choice([1e-4,3e-4,1e-3]));t1=float(rng.choice([3e-5,1e-4,3e-4]))
    c=P.run(S,R=32,B=B,seed=int(rng.integers(1<<30)),t=np.exp(rng.uniform(np.log(1.7),np.log(4.5),32)),lr=lr,g0=g0,g1=1.,t0=t0,t1=t1);a=P.acc(c);n+=32
    for x,q in zip(c,a): seen[x.tobytes()]=float(q)
    for k in(('B',B),('steps',S),('lr',lr),('g0',g0),('t0',t0),('t1',t1)): st.setdefault(k,[]).append(np.sort(a)[-3:].mean())
    for j in np.argsort(-a)[:4]:
        k=c[j].tobytes()
        if k not in pol and a[j]>np.sort(list(seen.values()))[-max(1,len(seen)//15)]: q,z=Q.descend(c[j],secs=.8,log=False,three=False);pol[k]=(q,z)
    if time.time()-T>lt: lt+=secs/6;print(f'  {time.time()-T:.0f}s {n} anneals, {len(seen)} distinct, raw best {max(seen.values()):.3f}, polished',sorted([p[0] for p in pol.values()])[::-1][:5],flush=True)
print({f'{k[0]}={k[1]}':round(float(np.mean(v)),3) for k,v in sorted(st.items(),key=lambda z:(z[0][0],z[0][1]))});top=[];
for q,z in sorted(pol.values(),key=lambda z:-z[0]):
    if all((z!=w).sum()>6 for _,w in top): top.append((q,z))
    if len(top)==300: break
fin=[Q.descend(z,secs=25) for _,z in top[:4]];json.dump([(int(q),''.join(map(str,z))) for q,z in sorted(fin+top,key=lambda z:-z[0])],open(f'out/many{tot}p{os.environ.get('PASSES','7')}_{nw}_{seed}_{sp}.json','w'));print(tot,nw,sp,'BEST',max(f[0] for f in fin),flush=True)
