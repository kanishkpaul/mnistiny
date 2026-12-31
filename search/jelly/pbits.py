"""Ramped probabilistic search for 1-bit weights: bit l is on with probability p. Margin variance is exact because bits are independent."""
import mlx.core as mx,numpy as np,time
class PBits:
    def __init__(s,F,Y,L,rows=None):
        s.K=max(rows) if rows else -(-L//10);s.L=L;s.F=(F[:,:s.K]/F[:,:s.K].std(0).mean()).astype(np.float32);s.Y=Y.astype(np.int32);s.P=mx.array(s.F);s.y=mx.array(s.Y)
        n=rows or [L//10+(c<L%10) for c in range(10)];m=np.zeros((s.K,10),np.float32)
        for c in range(10): m[:n[c],c]=1
        s.m=mx.array(m);s.cls=np.repeat(np.arange(10),n);s.fea=np.concatenate([np.arange(k) for k in n]);fx=np.zeros((s.K,10),np.float32);fx[0,0]=1;s.fx=mx.array(fx)
        def loss(th,lt,ph,oh,y,eps,tau,g,lam):
            p=mx.sigmoid(th);h=(mx.logaddexp(th,mx.array(0.0))-th*p)*s.m*(1-s.fx);p=(p*(1-s.fx)+s.fx)*s.m;v=p*(1-p)*(1-s.fx);R=len(th)
            S=mx.einsum('nk,rkc->rnc',ph,p);V=mx.einsum('nk,rkc->rnc',ph*ph,v);ix=mx.broadcast_to(y[None,:,None],(R,len(y),1));a=mx.take_along_axis(S,ix,-1)-S;w=mx.take_along_axis(V,ix,-1)+V
            z=-(a+lam*mx.sqrt(w+1e-6)*eps)*mx.exp(lt)[:,None,None]-1e9*oh[None];q=mx.exp(-mx.logaddexp(mx.logsumexp(z,axis=-1),mx.array(0.0)))
            return (((1-mx.power(q+1e-12,g))/g).mean(1)-tau*h.sum((1,2))).sum()
        vg=mx.value_and_grad(loss,argnums=(0,1))
        def step(th,lt,m1,v1,m2,v2,i,eps,tau,g,lr,b1,b2,tl,mk,lam):
            l,(a,b)=vg(th,lt,s.P[i],mx.eye(10)[s.y[i]],s.y[i],eps,tau,g,lam);m1=.9*m1+.1*a;v1=.99*v1+.01*a*a;m2=.9*m2+.1*b;v2=.99*v2+.01*b*b
            return th-mk*lr*(m1/b1)/(mx.sqrt(v1/b2)+1e-10),lt-tl*lr*(m2/b1)/(mx.sqrt(v2/b2)+1e-10),m1,v1,m2,v2,l
        s.step=mx.compile(step)
    def bits(s,th): c=(np.array(th)[:,s.fea,s.cls]>0).astype(np.int8);c[:,0]=1;return c
    def W(s,c): W=np.zeros((len(c),s.K,10),np.float32);W[:,s.fea,s.cls]=c;return W
    def acc(s,c): return np.concatenate([np.array((mx.einsum('nk,rkc->rnc',s.P,mx.array(s.W(c[i:i+16]))).argmax(-1)==s.y).astype(mx.float32).mean(1)) for i in range(0,len(c),16)])*100
    def run(s,steps=4000,R=16,B=8192,seed=0,t0=1e-3,t1=1e-4,lr=.1,g0=.02,g1=.02,t=1.,tlr=0.,l0=0.,ramp=.85,th=None,mask=None):
        rng=np.random.default_rng(seed);mx.random.seed(seed);th=mx.random.normal((R,s.K,10))*.3 if th is None else mx.array(th);lt=mx.array(np.log(np.broadcast_to(np.asarray(t,np.float32),(R,))).astype(np.float32));z=mx.zeros_like;st=[th,lt,z(th),z(th),z(lt),z(lt)];mk=mx.array(1.0) if mask is None else mx.array(mask.astype(np.float32));f32=lambda x:mx.array(x,mx.float32)
        for k in range(steps):
            f=k/max(steps-1,1);i=mx.array(rng.integers(0,len(s.Y),B).astype(np.int32))
            *st,l=s.step(*st,i,mx.random.normal((R,B,10)),f32(t0*(t1/t0)**f),f32(g0+(g1-g0)*f),f32(lr*(1 if f<.7 else (1-f)/.3+.05)),f32(1-.9**(k+1)),f32(1-.99**(k+1)),f32(tlr),mk,f32(l0+(1-l0)*min(1.,f/ramp)));mx.eval(st,l)
        s.th=st[0];s.t=np.exp(np.array(st[1]));return s.bits(st[0])
