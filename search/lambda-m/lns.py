"""population repair search. usage: lns.py secs seed nlines out.json start.json...   start files: lists whose items end in the 47 codes; items start with the count"""
import sys,json
from gsearch import *
secs,seed,nl,out=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];F,Y=train();s=G(F,Y);rng=np.random.default_rng(seed);T=time.time()
L=[b for f in sys.argv[5:] for b in json.load(open(f))];L.sort(key=lambda b:-b[0]);pop=[];seen={}
def keep(q,w):
    if q>=57600: seen[bytes(prog(w)).hex()]=int(q)
for b in L:
    if len(pop)==nl or time.time()-T>secs*.3: break
    w=np.array(b[-1])
    if all((w!=p[1]).sum()>8 for p in pop): q,w=s.descend(w,secs=3,top=250);keep(q,w);pop.append((q,w))
print('start',[p[0] for p in pop],round(time.time()-T),flush=True);nl=len(pop);bt=[float(s.J(p[1][None])[1][0]) for p in pop];r=win=0;ch=16;lt=secs/6;stat={}
while time.time()-T<secs:
    ix=[(r*ch+k)%nl for k in range(ch)];th=np.full((ch,K,V),-14.,np.float32);mk=np.zeros((ch,K));nf=rng.choice([5,8,12,18,26,36],ch)
    for a,k in enumerate(ix):
        th[a,np.arange(K),pop[k][1]]=0;fr=rng.choice(K,nf[a],replace=False);th[a,fr]=rng.normal(size=(nf[a],V))*.1;mk[a,fr]=1
        if nl>1 and rng.random()<.4:                                         # crossover: pull the reopened bytes towards another line
            o=pop[(k+1+rng.integers(nl-1))%nl][1];th[a,fr,o[fr]]+=2
    l0=float(rng.choice([0.,.3]));t0=float(np.exp(rng.uniform(np.log(1e-4),np.log(2e-3))));g1=float(rng.choice([.6,1.]))
    c=s.run(steps=int(rng.choice([250,400])),R=ch,B=4096,seed=int(rng.integers(1<<30)),t=np.exp(rng.uniform(np.log(1.2),np.log(5),ch)),t0=t0,t1=3e-5,lr=.12,g0=.6,g1=g1,l0=l0,th=th,mask=mk);a=s.accs(c)
    done=0
    for i in np.argsort(-(a-np.array([pop[k][0] for k in ix]))):
        k=ix[i];q,z=int(a[i]),c[i]
        if (z==pop[k][1]).all() or q<pop[k][0]-60 or done>=7: continue
        q,z=s.descend(z,secs=1,top=140,two=q>pop[k][0]-25);done+=1;keep(q,z)
        if q>pop[k][0] and all((z!=p[1]).sum()>8 for j,p in enumerate(pop) if j!=k): pop[k]=(q,z);win+=1;stat[int(nf[i])]=stat.get(int(nf[i]),0)+1
    r+=1
    if time.time()-T>lt: lt+=secs/6;print(f'  {time.time()-T:.0f}s round {r} wins {win} {stat} lines {sorted([p[0] for p in pop])[::-1]} kept {len(seen)}',flush=True)
json.dump(sorted([[v,code(bytes.fromhex(k)).tolist()] for k,v in seen.items()],key=lambda z:-z[0]),open(out,'w'));print('BEST',max(seen.values()),len(seen))
