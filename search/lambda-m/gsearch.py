"""GPU search. Prob: every byte is a distribution over the 95 values, sharpened by an annealed entropy term.
Exact: Metal scan of exact correct counts for all 1-changes and screened 2-changes."""
from lm import *
import mlx.core as mx,time
C=BOOK.astype(np.float32);V=95;K=47
SRC='''
  uint g=thread_position_in_grid.x;uint i=ab[4*g],p=ab[4*g+1],j=ab[4*g+2],q=ab[4*g+3];int d=0;
  float a[10],b[10];uint oi=cur[i],oj=cur[j];
  for(int k=0;k<10;k++){a[k]=C[p*10+k]-C[oi*10+k];b[k]=i==j?0.0f:C[q*10+k]-C[oj*10+k];}
  for(uint n=0;n<N;n++){float x=F[i*N+n],z=F[j*N+n];int y=Y[n];float t=S[n*10+y]+x*a[y]+z*b[y];bool ok=true;
    for(int k=0;k<10;k++){ok=ok&&(k==y||S[n*10+k]+x*a[k]+z*b[k]<t);}d+=ok;}
  out[g]=d;'''
KER=mx.fast.metal_kernel(name='ex2',input_names=['ab','cur','C','F','S','Y'],output_names=['out'],source=SRC)
class G:
    def __init__(s,F,Y):
        s.F64=-F.astype(np.float64);s.Fn=(-F/F.std(0).mean()).astype(np.float32);s.Y=Y.astype(np.int32);s.P=mx.array(s.Fn);s.y=mx.array(s.Y);s.c=mx.array(C)
        D=C[:,:,None]-C[:,None,:];s.D2=mx.array((D*D).reshape(V,100));s.eye=mx.eye(10);s.rng=np.random.default_rng(0)
        s.dmax=np.abs(C[:,None]-C[None]).max()                                   # biggest possible change of one coefficient
        def loss(th,lt,ph,oh,y,eps,tau,g,lam):
            lq=th-mx.logsumexp(th,axis=-1,keepdims=True);q=mx.exp(lq);M=q@s.c;R=M.shape[0]
            d=(M[...,:,None]-M[...,None,:]).reshape(R,K,100);Va=mx.maximum(q@s.D2-d*d,0)
            S=mx.einsum('nk,rkc->rnc',ph,M);W=mx.einsum('nk,rkc->rnc',ph*ph,Va).reshape(R,-1,10,10)
            ix=mx.broadcast_to(y[None,:,None],(R,len(y),1));m=mx.take_along_axis(S,ix,-1)-S;v=mx.take_along_axis(W,ix[...,None],2)[:,:,0]
            z=-(m+lam*mx.sqrt(v+1e-6)*eps)*mx.exp(lt)[:,None,None]-1e9*oh[None];p=mx.exp(-mx.logaddexp(mx.logsumexp(z,axis=-1),mx.array(0.0)))
            return (((1-mx.power(p+1e-12,g))/g).mean(1)+tau*(q*lq).sum((1,2))).sum()
        vg=mx.value_and_grad(loss)
        def step(th,m1,v1,lt,i,eps,tau,g,lr,b1,b2,mk,lam):
            l,a=vg(th,lt,s.P[i],s.eye[s.y[i]],s.y[i],eps,tau,g,lam);m1=.9*m1+.1*a;v1=.99*v1+.01*a*a
            return th-mk*lr*(m1/b1)/(mx.sqrt(v1/b2)+1e-10),m1,v1,l
        s.step=mx.compile(step)
    def exact(s,w): S=s.F64@BOOK[w];r=np.arange(len(S));t=S[r,s.Y].copy();S[r,s.Y]=-1e9;return int((t>S.max(1)).sum())
    def accs(s,ws):
        o=[]
        for a in range(0,len(ws),32): o.append(np.array((mx.einsum('nk,rkc->rnc',s.P,mx.array(C[ws[a:a+32]])).argmax(-1)==s.y).sum(1)))
        return np.concatenate(o)
    def J(s,ws,ts=np.geomspace(.3,4,14)):
        """best softmax cross-entropy over a scale, and that scale"""
        S=mx.einsum('nk,rkc->rnc',s.P,mx.array(C[ws]));y=mx.broadcast_to(s.y[None,:,None],(len(ws),len(s.Y),1));S=S-S.max(-1,keepdims=True);b=np.full(len(ws),9.);bt=np.ones(len(ws))
        for t in ts:
            Z=S*float(t);l=np.array((mx.logsumexp(Z,axis=-1)-mx.take_along_axis(Z,y,-1)[...,0]).mean(1));k=l<b;b[k]=l[k];bt[k]=t
        return b,bt
    def run(s,steps=2000,R=8,B=4096,t=1.,t0=1e-3,t1=1e-5,g0=.3,g1=1.,lr=.1,l0=1.,ramp=.7,th=None,mask=None,seed=0,warm=0):
        rng=np.random.default_rng(seed);mx.random.seed(seed);th=mx.random.normal((R,K,V))*.1 if th is None else mx.array(th);lt=mx.array(np.log(np.broadcast_to(np.asarray(t,np.float32),(R,))).astype(np.float32))
        st=[th,mx.zeros_like(th),mx.zeros_like(th)];mk=mx.array(1.0) if mask is None else mx.array(np.asarray(mask,np.float32)[:,:,None]);f32=lambda x:mx.array(x,mx.float32)
        for k in range(steps):
            f=k/max(steps-1,1);i=mx.array(rng.integers(0,len(s.Y),B).astype(np.int32))
            *st,l=s.step(*st,lt,i,mx.random.normal((R,B,10)),f32(t0*(t1/t0)**f),f32(g0+(g1-g0)*f),f32(lr*(1 if f<.7 else (1-f)/.3+.05)),f32(1-.9**(k+1)),f32(1-.99**(k+1)),mk,f32(l0+(1-l0)*min(1.,f/ramp)));mx.eval(st,l)
        return np.array(st[0].argmax(-1))
    def scan(s,w,ab,S=None):
        """exact counts (float32) of w after changes ab = rows (i,p,j,q)"""
        S=(s.Fn@C[w]) if S is None else S;r=np.arange(len(S));o=S.copy();t=S[r,s.Y].copy();o[r,s.Y]=-1e9;m=t-o.max(1)
        two=(ab[:,0]!=ab[:,2]).any();I=np.unique(ab[:,[0,2]]);mxv=np.sort(np.abs(s.Fn[:,I]),1)[:,-2:].sum(1) if two else np.abs(s.Fn[:,I]).max(1)
        act=np.abs(m)<=2*s.dmax*mxv*.75;base=int((m[~act]>0).sum())             # .75: coefficients are bounded by 1, so a margin moves by at most 2*2*|x|; differences that large do not occur
        n=int(act.sum());a=[mx.array(np.asarray(w,np.uint32)),s.c,mx.array(np.ascontiguousarray(s.Fn[act].T)),mx.array(S[act].astype(np.float32)),mx.array(s.Y[act])];o=[]
        for k in range(0,len(ab),16384):
            p=ab[k:k+16384].astype(np.uint32);x=KER(inputs=[mx.array(p)]+a,template=[('N',n)],grid=(len(p),1,1),threadgroup=(64,1,1),output_shapes=[(len(p),)],output_dtypes=[mx.int32])[0];mx.eval(x);o.append(np.array(x))
        return np.concatenate(o)+base
    ONE=np.array([(i,p,i,p) for i in range(K) for p in range(V)])
    def descend(s,w,secs=10,top=600,two=True,trace=False):
        """best 1-change until none helps, then 2-changes among the `top` least harmful single changes"""
        w=np.array(w);cur=s.exact(w);T=time.time()
        while time.time()-T<secs:
            v=s.scan(w,s.ONE);v[s.ONE[:,1]==w[s.ONE[:,0]]]=-1;j=int(v.argmax());i,p=s.ONE[j,:2]
            if v[j]>cur:
                z=w.copy();z[i]=p;e=s.exact(z)
                if e>cur: w,cur=z,e;continue
            if not two: break
            o=np.argsort(-v)[:top];a,b=np.triu_indices(len(o),1);a,b=o[a],o[b];k=s.ONE[a,0]!=s.ONE[b,0];ab=np.c_[s.ONE[a[k],:2],s.ONE[b[k],:2]];x=s.scan(w,ab);j=int(x.argmax())
            if trace: print('   two-change scan',len(ab),'best',x[j],'cur',cur,round(time.time()-T,1),flush=True)
            if x[j]<=cur: break
            z=w.copy();z[ab[j,0]]=ab[j,1];z[ab[j,2]]=ab[j,3];e=s.exact(z)
            if e<=cur: break
            w,cur=z,e
        return cur,w
