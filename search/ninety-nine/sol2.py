"""two-layer solver. weights: L=f*(c-1)+10c bytes, each a distribution over the 249 usable codes, sharpened to one value"""
import numpy as np,mlx.core as mx,time,sys
def book(kmax=10): return np.array([[np.sin(float(b**k)) for k in range(1,kmax+1)] for b in range(250)],np.float32)
C=book();BAD=[127]                                       # byte 127 breaks in the benchmark
def layout(f,c): return [(k,i) for k in range(c-1) for i in range(f)]+[(c-1,i) for i in range(10*c)]
class Net:
    """lens = length of each weight row; hidden unit v*c+k = features . row k power v; output v = first row power v"""
    def __init__(s,lens,F,Y,C=C):
        s.c=c=len(lens);s.K=C.shape[1];s.L=sum(lens);s.fm=max(lens);s.C=mx.array(C);s.C2=mx.array(C*C);s.F=mx.array(F[:,:s.fm]);s.Y=mx.array(Y.astype(np.int32));s.V=len(C);g=np.full((c,s.fm),s.L);a=0
        for k,n in enumerate(lens): g[k,:n]=np.arange(a,a+n);a+=n
        s.g=mx.array(g.ravel());m=np.zeros(s.V,np.float32);m[BAD]=-1e9;s.ban=mx.array(m);assert lens[0]>=s.K*c
    def grid(s,M): R=M.shape[0];return mx.concatenate([M,mx.zeros((R,1,s.K))],1)[:,s.g].reshape(R,s.c,s.fm,s.K)
    def forward(s,M,ix=None,Var=None,key=None,lam=0.):
        x=s.F if ix is None else s.F[ix];R=M.shape[0];n=len(x);lin=lambda x,W:mx.einsum('nf,rcfk->rnkc',x,W).reshape(R,n,-1);W=s.grid(M);h=lin(x,W);O=W[:,0,:s.K*s.c]
        if Var is not None: V=s.grid(Var);h=h+lam*mx.sqrt(lin(x*x,V)+1e-9)*mx.random.normal(h.shape)
        q=h*h;o=q@O
        if Var is not None: o=o+lam*mx.sqrt((q*q)@V[:,0,:s.K*s.c]+1e-9)*mx.random.normal(o.shape)
        return o
    def train(s,steps=4000,R=4,B=1024,lr=.05,lr1=None,t0=3e-4,t1=3e-3,seed=0,lam0=.3,sm=.0,verbose=False,th=None,T=60,poolix=None,lt0=-6.,wd=0.,wd1=None,lamf=.5):
        mx.random.seed(seed);rng=np.random.default_rng(seed);th=mx.random.normal((R,s.L,s.V))*.3 if th is None else mx.array(th);lt=mx.array(np.full(R,lt0,np.float32))
        def loss(p,ix,y,tau,lam):
            th,lt=p;lq=(th+s.ban);lq=lq-mx.logsumexp(lq,-1,keepdims=True);q=mx.exp(lq);M=q@s.C;Var=mx.maximum(q@s.C2-M*M,0)
            z=s.forward(M,ix,Var,None,lam);z=z*mx.exp(lt)[:,None,None];l=mx.logsumexp(z,-1)-mx.take_along_axis(z,mx.broadcast_to(y[None,:,None],(z.shape[0],len(y),1)),-1)[...,0]
            H=-(q*mx.maximum(lq,-50)).sum(-1).mean(-1);return (l.mean(1)+tau*H).sum()
        vg=mx.value_and_grad(loss);m=[mx.zeros_like(th),mx.zeros_like(lt)];v=[mx.zeros_like(th),mx.zeros_like(lt)]
        def step(th,lt,m0,m1,v0,v1,ix,y,tau,lam,lr,b1,b2,wk):
            l,(g0,g1)=vg((th,lt),ix,y,tau,lam);m0=.9*m0+.1*g0;m1=.9*m1+.1*g1;v0=.99*v0+.01*g0*g0;v1=.99*v1+.01*g1*g1
            return th*(1-lr*wk)-lr*(m0/b1)/(mx.sqrt(v0/b2)+1e-9),lt-.02*(m1/b1)/(mx.sqrt(v1/b2)+1e-9),m0,m1,v0,v1,l
        st=mx.compile(step,inputs=mx.random.state,outputs=mx.random.state);N=len(s.Y);f32=lambda a:mx.array(a,mx.float32);tt=time.time();S=(th,lt,m[0],m[1],v[0],v[1])
        for k in range(steps):
            a=k/steps;ix=rng.integers(0,N,B) if poolix is None else poolix[rng.integers(0,len(poolix),B)];ix=mx.array(ix.astype(np.int32));tau=t0*(t1/t0)**a*(0 if a<.2 else 1)*T
            *S,l=st(*S,ix,s.Y[ix],f32(tau),f32(lam0+(1-lam0)*min(1,a/lamf)),f32(lr*(1 if a<.6 else (1-a)/.4+.03)),f32(1-.9**(k+1)),f32(1-.99**(k+1)),f32(wd if wd1 is None else wd*(wd1/wd)**a));mx.eval(S,l)
            if verbose and k%(steps//8)==0: 
                q=mx.softmax(S[0]+s.ban,-1);print('  ',k,'loss %.4f'%(l.item()/R),'peak %.2f'%q.max(-1).mean().item(),round(time.time()-tt,1),flush=True)
        return np.array((S[0]+s.ban).argmax(-1)),S
    def acc(s,w,lo,hi):
        M=s.C[mx.array(w)];r=0
        for a in range(lo,hi,10000): ix=mx.arange(a,min(a+10000,hi));r=r+(s.forward(M,ix).argmax(-1)==s.Y[ix]).sum(1)
        return np.array(r)
