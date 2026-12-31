"""exhaustive 1/2/3-bit descent on exact training accuracy (Metal)."""
import mlx.core as mx,numpy as np,time,json,itertools
SRC='''
  uint g=thread_position_in_grid.x;uint a=ab[2*g],b=ab[2*g+1];int c=third[0];
  uint ca=cls[a],cb=cls[b];uint fa=fea[a]*N,fb=fea[b]*N;float sa=sg[a],sb=sg[b];int d=0;
  for(uint i=0;i<N;i++){float z[10];for(uint k=0;k<10;k++)z[k]=S[i*10+k];
    z[ca]+=sa*phi[fa+i];if(b!=a)z[cb]+=sb*phi[fb+i];
    int y=y_[i];float zy=z[y];bool ok=true;for(int k=0;k<10;k++)ok=ok&&(k==y||z[k]<zy);d+=ok;}
  out[g]=d;
'''
K_=mx.fast.metal_kernel(name='flips',input_names=['ab','third','cls','fea','sg','S','phi','y_'],output_names=['out'],source=SRC)
class Flip:
    def __init__(s,F,Y,L,rows=None):
        s.F=(F/F.std(0).mean()).astype(np.float32);s.Y=Y.astype(np.int32);s.L=L;q,r=divmod(L,10);n=rows or [q+(c<r) for c in range(10)]
        s.cls=np.repeat(np.arange(10),n).astype(np.uint32);s.fea=np.concatenate([np.arange(k) for k in n]).astype(np.uint32)
        s.P1=np.array([(a,a) for a in range(1,L)]+[(a,b) for a in range(1,L) for b in range(a+1,L)],np.uint32)   # bit 0 is fixed at 1
        s.mx=np.abs(s.F[:,:max(n)]).max(1)
    def scores(s,c):
        W=np.zeros((s.F.shape[1],10),np.float32);W[s.fea,s.cls]=c;return s.F@W
    def acc(s,c):
        S=s.scores(c);return int((S.argmax(1)==s.Y).sum())
    def pairs(s,c,S,k,P=None):
        """correct counts for every pair in P applied on top of code c with scores S; only images k flips can still change are scanned"""
        r=np.arange(len(S));o=S.copy();sy=S[r,s.Y].copy();o[r,s.Y]=-1e9;m=sy-o.max(1);act=np.abs(m)<=k*s.mx*1.0001;base=int((m[~act]>0).sum());P=s.P1 if P is None else P
        o=[];St=mx.array(S[act]);Ph=mx.array(np.ascontiguousarray(s.F[act].T));y=mx.array(s.Y[act]);sg=mx.array((1-2*np.asarray(c)).astype(np.float32));cl,fe=mx.array(s.cls),mx.array(s.fea);n=int(act.sum())
        for a in range(0,len(P),16384):
            p=P[a:a+16384];x=K_(inputs=[mx.array(p),mx.array([0],dtype=mx.int32),cl,fe,sg,St,Ph,y],template=[('N',n)],grid=(len(p),1,1),threadgroup=(64,1,1),output_shapes=[(len(p),)],output_dtypes=[mx.int32])[0];mx.eval(x);o.append(np.array(x))
        return np.concatenate(o)+base
    def descend(s,c,secs=60,log=True,three=True,rng=np.random.default_rng(0)):
        c=np.array(c,np.int8);t=time.time();cur=s.acc(c);first=cur
        while time.time()-t<secs:
            S=s.scores(c);v=s.pairs(c,S,2);j=int(v.argmax())
            if v[j]>cur:
                a,b=s.P1[j];c[a]^=1
                if b!=a:c[b]^=1
                cur=int(v[j]);continue
            if not three: break
            # third bit first: try the most promising pairs of every single flip, ordered by single-flip score
            one=v[:s.L-1];hit=False
            for a in np.argsort(-one)+1:
                if time.time()-t>secs: break
                d=c.copy();d[a]^=1;w=s.pairs(d,s.scores(d),2,s.P1[s.L-1:]);j=int(w.argmax())
                if w[j]>cur: x,b=s.P1[s.L-1+j];d[x]^=1;d[b]^=1;c=d;cur=int(w[j]);hit=True;break
            if not hit: break
        assert s.acc(c)==cur,(s.acc(c),cur)
        if log: print(f'  {first} -> {cur}  ({first/600:.3f} -> {cur/600:.3f})  {time.time()-t:.0f}s',flush=True)
        return cur,c
