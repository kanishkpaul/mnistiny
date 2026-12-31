"""Port of Scribble's scoring + program packing + official scoring with logging."""
import numpy as np, subprocess, hashlib, json, time, os, sys, math
D=os.path.dirname(os.path.abspath(__file__)); W=D+'/work/'
SHARPEN,BIAS=1.2,0.7
def base(n): return int(math.floor(256**(n/10)+1e-9))
def load():
    m=np.fromfile(W+'metric.f32','<f4'); nf=int((1+4*len(m))**.5-1)//2
    return m[:nf].astype('f8'), m[nf:].reshape(nf,nf).astype('f8'), nf
def weights(ids):
    c,M,nf=load(); S=np.fromfile(W+'S.f32','<f4').reshape(-1,nf)[ids].astype('f8')
    f=SHARPEN*(S-c); w=f@M.T; return w, -(BIAS/2*(w*f).sum(1)+w@c)
def pack(ids,n):
    b=base(n); assert max(ids)<b
    v=0
    for k in reversed(ids): v=v*b+int(k)
    return v.to_bytes(n,'big')
def unpack(p):
    b=base(len(p)); v=int.from_bytes(p,'big'); r=[]
    for _ in range(10): v,q=divmod(v,b); r.append(q)
    return r
def official(path,split):
    a=subprocess.run([D+'/../../check/cache/scribble/scribble',path],stdin=open(W+split+'.raw','rb'),capture_output=True,check=True).stdout
    a=np.array(a.split(),int); y=np.fromfile(W+split+'.lab','u1'); assert len(a)==len(y); return a,y
def score(path,test=True):
    p=open(path,'rb').read(); a,y=official(path,'train'); r=dict(time=time.strftime('%FT%T%z'),file=os.path.relpath(path,D),bytes=len(p),sha256=hashlib.sha256(p).hexdigest(),hex=p.hex(),train=float((a==y).mean()))
    if test:
        a,y=official(path,'test'); r['test']=float((a==y).mean())
        open(D+'/test_log.jsonl','a').write(json.dumps(r)+'\n')
    return r
if __name__=='__main__':
    for f in sys.argv[1:]: print(json.dumps(score(f)),unpack(open(f,'rb').read()))
