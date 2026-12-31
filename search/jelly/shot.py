"""test the n best-by-training files from given pools (exact port), log all. usage: shot.py total n pool.json..."""
import sys,json,hashlib,time
import mlx.core as mx;mx.set_default_device(mx.cpu)
from pre import *;from build import program,tobytes,safe
tot,n=int(sys.argv[1]),int(sys.argv[2]);S={c:v for f in sys.argv[3:] for v,c in json.load(open(f)) if v<90000 and safe(c)};sel=sorted(S.items(),key=lambda z:-z[1])[:n]
done={json.loads(l)['sha256'] for l in open('test_log.jsonl','a+')};pre='Z+Ɲ$9¡½µ_ƝæịI²µ';tb='⁹×þ5÷⁵ÆS'
FX={}
for sp in('train','test'):
    X,Y=load(sp);FX[sp]=(pfeats(X,pre,tb,31).astype(np.float64),Y)
log=open('test_log.jsonl','a')
for r,(c,v) in enumerate(sel):
    raw=tobytes(program([int(z) for z in c],pre,tb));assert len(raw)==tot;L=len(c);W=np.zeros((31,10));i=0
    for k in range(10): m=L//10+(k<L%10);W[:m,k]=[int(z) for z in c[i:i+m]];i+=m
    q={sp:int(((F[:,:31]@W).argmax(1)==Y).sum()) for sp,(F,Y) in FX.items()};h=hashlib.sha256(raw).hexdigest()
    print(tot,'rank by train',r+1,'pool',v,q,h[:8],'(already logged)' if h in done else '')
    log.write(json.dumps(dict(time=time.strftime('%F %T'),bytes=tot,batch=len(sel),sha256=h,train=q['train'],test=q['test'],n=10000,how='port',front=pre+tb,bits=c,note='round2'))+'\n')
    open(f'out/j{tot}_{h[:8]}.jelly','wb').write(raw)
