"""test shots for new layout + first front end (93+rows code bytes)"""
import json,hashlib,sys,numpy as np;sys.path[:0]=['.','../lambda-m'];from lm import images;from build2 import pred2
Y=images('test')[1];F=np.load('T6.npy').reshape(-1,6,6,4);L='test_log.jsonl';seen={json.loads(l)['id'] for l in open(L)};m=float(sys.argv[2]);R=[]
for l in open(sys.argv[1]):
    d=json.loads(l)
    if d['clean']<m or d.get('fe','OLD')!='OLD': continue
    i=hashlib.sha256(json.dumps([d['nf'],d['ch'],'OLD']).encode()).hexdigest()[:12]
    if i in seen: continue
    seen.add(i);r=dict(id=i,fe='OLD',bytes=sum(d['lens'])+93+len(d['lens']),nf=d['nf'],lens=d['lens'],seed=d['seed'],clean=round(d['clean'],3),dist=round(d['dist'],3),test=int((pred2(F,d['nf'],d['ch'])==Y).sum()));R.append(r);open(L,'a').write(json.dumps(r)+'\n')
for r in sorted(R,key=lambda r:(r['bytes'],-r['test'])): print(r['bytes'],r['nf'],r['lens'],r['clean'],r['dist'],r['test'])
print(len(seen),'lines in log; mean of test minus train',np.mean([r['test']/100-r['clean'] for r in R]) if R else '')
