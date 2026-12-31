"""repair search, 9 passes, optional extra bit; keeps every good solution visited. usage: lns.py secs seed total nlines start.json..."""
import sys,json
from pbits import *;from flips import *;from pre import *;from build import program,safe
secs,seed,tot,nl=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]);X,Y=load();pre='Z+Ɲ$9¡½µ_ƝæịI²µ';tb='⁹×þ5÷⁵ÆS'
L0=nbits(pre,tb,tot);L=int((tot-40)*np.log2(250)+.35);ok=lambda c:len(program([int(z) for z in c],pre,tb))==tot   # the extra bit only fits if the number stays under 250^digits
K=-(-L//10);F=pfeats(X,pre,tb,K)[:,:K];P=PBits(F,Y,L);Q=Flip(F,Y,L);rng=np.random.default_rng(seed)
def grow(c,l):
    """same weights, laid out for L bits"""
    n=[l//10+(k<l%10) for k in range(10)];W=np.zeros((K,10),np.int8);i=0
    for k in range(10): W[:n[k],k]=c[i:i+n[k]];i+=n[k]
    return W[P.fea,P.cls].astype(np.int8)
S={}
for f in sys.argv[5:]:
    for v,*_,c in json.load(open(f)):
        if len(c) in(L,L0): S[grow([int(z) for z in c],len(c)).tobytes()]=v
S=sorted(S.items(),key=lambda z:-z[1]);cand=[np.frombuffer(k,np.int8).copy() for k,_ in S];print(tot,'B bits',L0,'->',L,'starts',len(cand),'fit',sum(map(ok,cand)),flush=True)
rng.shuffle(cand[:3*nl]) if False else None
order=np.arange(len(cand));pop=[];seen={}
def keep(q,z):
    if ok(z) and safe(z): seen[''.join(map(str,z))]=int(q)
for i in order:
    if len(pop)==nl: break
    q,z=Q.descend(cand[i],secs=2,log=False,three=False)
    if ok(z) and all((z!=p[1]).sum()>10 for p in pop): pop.append((q,z));keep(q,z)
pop0=[p[0] for p in pop];nl=len(pop);print('start',pop0,flush=True);T=time.time();r=win=0;ch=16;lt=secs/5
while time.time()-T<secs:
    par=[pop[(r*ch+k)%nl] for k in range(ch)];th=np.zeros((ch,P.K,10),np.float32);mk=np.zeros_like(th)
    for i,(a,c) in enumerate(par):
        W=P.W(c[None])[0];th[i]=(2*W-1)*12;m=np.zeros((P.K,10),bool);k=rng.integers(4)
        if k==0: m[:,rng.choice(10,2,replace=False)]=1
        elif k==1: m[rng.choice(P.K,int(rng.integers(4,10)),replace=False)]=1
        elif k==2: m[np.ix_(rng.choice(P.K,int(rng.integers(10,20)),replace=False),rng.choice(10,int(rng.integers(3,6)),replace=False))]=1
        else: m=rng.random((P.K,10))<rng.uniform(.1,.35)
        th[i][m]=rng.normal(size=m.sum())*.3;mk[i]=m
    c=P.run(350,R=ch,B=2048,seed=int(rng.integers(1<<30)),t=np.exp(rng.uniform(np.log(1.8),np.log(5),ch)),t0=float(rng.choice([3e-4,1e-3])),t1=5e-5,lr=.15,g0=float(rng.choice([.02,.5])),g1=1.,l0=float(rng.choice([0.,.5])),th=th,mask=mk)
    a=np.round(P.acc(c)*600).astype(int)
    for i in np.argsort(-a)[:4]:
        k=(r*ch+i)%nl;q,z=a[i],c[i]
        if (z!=pop[k][1]).any() and q>pop[k][0]-60: q,z=Q.descend(z,secs=1.,log=False,three=False)
        if q>pop[k][0]-25: keep(q,z)
        if ok(z) and q>pop[k][0] and all((z!=p[1]).sum()>10 for j,p in enumerate(pop) if j!=k): pop[k]=(q,z);win+=1
    r+=1
    if time.time()-T>lt: lt+=secs/5;print(f'  {time.time()-T:.0f}s round {r} wins {win} lines {[p[0] for p in pop]} kept {len(seen)}',flush=True)
json.dump(sorted([(v,k) for k,v in seen.items()],key=lambda z:-z[0]),open(f'out/x{tot}_{seed}.json','w'));print(tot,'BEST',max(seen.values()),'kept',len(seen))
