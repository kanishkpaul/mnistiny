"""Symbolic pipeline variants. Each piece is (Jelly text, batch NumPy function); a program is smoothing + root + gradient + table + projection."""
from feats import *
def binom_rows(X,n):
    A=X.astype(np.float32)
    for _ in range(n): A=A[:,:-1]+A[:,1:]
    return A
def box(A,n): c=np.cumsum(np.pad(A.astype(np.float32),((0,0),(1,0),(0,0))),1);return c[:,n:]-c[:,:-n]
T=lambda A:A.transpose(0,2,1)
SM={'':lambda X:X.astype(np.float32),'Z':lambda X:T(X).astype(np.float32)}
for n in range(1,10):
    d=str(n);SM[f'Z+Ɲ${d}¡']=lambda X,n=n:smooth(X,n);SM[f'+Ɲ{d}¡']=lambda X,n=n:binom_rows(X,n);SM[f'Z+Ɲ{d}¡']=lambda X,n=n:binom_rows(T(X),n)
    if n>1: SM[f'+{d}\\']=lambda X,n=n:box(X,n);SM[f'Z+{d}\\']=lambda X,n=n:box(T(X),n);SM[f'Z+{d}\\$⁺']=lambda X,n=n:box(T(box(T(X),n)),n)
RT={'½':np.sqrt,'':lambda A:A,'ẞ':None}
DV={str(n):n for n in range(1,10)};DV['⁵']=10;DV['⁴']=16
j=lambda m:np.arange(1,m+1)[:,None].astype(float);i_=lambda n:np.arange(1,n+1)[None].astype(float)
TB={}
for F_,fn in(('ÆS',np.sin),('ÆẠ',np.cos)):
    for dn,n in DV.items():
        for dd,d in DV.items(): TB[f'⁹×þ{dn}÷{dd}{F_}']=lambda m,n=n,d=d,fn=fn:fn(j(m)*i_(n)/d)
        TB[f'⁹½×þ{dn}{F_}']=lambda m,n=n,fn=fn:fn(np.sqrt(j(m))*i_(n));TB[f'⁹×þ{dn}½{F_}']=lambda m,n=n,fn=fn:fn(np.sqrt(j(m)*i_(n)))
        TB[f'⁹÷þ{dn}{F_}']=lambda m,n=n,fn=fn:fn(j(m)/i_(n));TB[f'⁹÷þ{dn}{F_}Ṛ']=lambda m,n=n,fn=fn:fn(j(m)/i_(n))[:,::-1]
def code(sm,rt,tb,grad='_ƝæịI²'): return f'{sm}{rt}µ{grad}µ{tb}ḋ€µ⁺Æiµ'
def feats(X,sm,rt,tb,grad='_ƝæịI²',need=32,_c={}):
    out=[]
    for a in range(0,len(X),6000):
        k=(sm,rt,grad,a,len(X))
        if k not in _c:
            if len(_c)>40: _c.clear()
            A=RT[rt](SM[sm](X[a:a+6000]))
            if grad=='_ƝæịI²': z=cgrad(A)**2
            elif grad=='_ƝæịI': z=cgrad(A)
            _c[k]=z
        z=_c[k];P=TB[tb](z.shape[1]).astype(np.float32);Q=TB[tb](z.shape[2]).astype(np.float32);P=P[:,:max(1,-(-need//(2*Q.shape[1])))]
        out.append(flat(np.einsum('pa,nab,qb->npq',P.T,z,Q.T,optimize=True)))
    return np.concatenate(out)
