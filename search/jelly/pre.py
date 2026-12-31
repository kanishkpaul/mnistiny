"""Front ends: Jelly text up to and including the separator -> complex orientation field (N x rows x cols)."""
from pipes import *
def smz(z,n):
    for _ in range(n): z=T(z);z=z[:,:-1]+z[:,1:]
    return z
def boxz(z,n):
    for _ in range(2): z=T(z);z=sum(z[:,i:z.shape[1]-n+1+i] for i in range(n))
    return z
f32=lambda X:X.astype(np.float32)
PRE={'_ƝæịI²µ':lambda X:cgrad(f32(X))**2,'½µ_ƝæịI²µ':lambda X:cgrad(np.sqrt(f32(X)))**2}
for n in range(1,10):
    PRE[f'_ƝæịIZ+Ɲ${n}¡²µ']=lambda X,n=n:smz(cgrad(f32(X)),n)**2
    PRE[f'½µ_ƝæịIZ+Ɲ${n}¡²µ']=lambda X,n=n:smz(cgrad(np.sqrt(f32(X))),n)**2
    PRE[f'Z+Ɲ${n}¡½µ_ƝæịI²µ']=lambda X,n=n:cgrad(np.sqrt(smooth(X,n)))**2
    PRE[f'Z+Ɲ${n}¡µ_ƝæịI²µ']=lambda X,n=n:cgrad(smooth(X,n))**2
    if n>1: PRE[f'_ƝæịIZ+{n}\\$⁺²µ']=lambda X,n=n:boxz(cgrad(f32(X)),n)**2
def pfeats(X,pre,tb='⁹×þ5÷⁵ÆS',need=32):
    out=[]
    for a in range(0,len(X),5000):
        z=PRE[pre](X[a:a+5000]);P=TB[tb](z.shape[1]).astype(np.float32);Q=TB[tb](z.shape[2]).astype(np.float32);P=P[:,:max(1,-(-need//(2*Q.shape[1])))]
        out.append(flat(np.einsum('pa,nab,qb->npq',P.T,z,Q.T,optimize=True)))
    return np.concatenate(out)
def nbits(pre,tb,total): return int((total-len(pre+tb+'ḋ€µ⁺Æiµ')-10)*np.log2(250))
import re as _re
def smtok(A,s):
    """apply a smoothing string made of Z, +Ɲ, +n\\ , Z+Ɲ$n¡ , +Ɲn¡"""
    while s:
        q=_re.match(r'\+ƝZ\$(\d)¡',s)
        if q:
            for _ in range(int(q[1])): A=T(A[:,:-1]+A[:,1:])
            s=s[q.end():];continue
        m=_re.match(r'(Z\+Ɲ\$(\d)¡)|(\+Ɲ(\d)¡)|(\+(\d)\\)|(\+Ɲ)|(Z)',s);g=m.groups();s=s[m.end():]
        if g[0]: A=smz(A,int(g[1]))
        elif g[2]:
            for _ in range(int(g[3])): A=A[:,:-1]+A[:,1:]
        elif g[4]: n=int(g[5]);A=sum(A[:,i:A.shape[1]-n+1+i] for i in range(n))
        elif g[6]: A=A[:,:-1]+A[:,1:]
        else: A=T(A)
    return A
class _P(dict):
    def __missing__(s,k):
        root=k.startswith('½µ');b=k[2:] if root else k;f=(lambda X:np.sqrt(f32(X))) if root else f32
        if b.startswith('_ƝæịI') and b.endswith('²µ'): S=b[5:-2];s[k]=lambda X:smtok(cgrad(f(X)),S)**2
        elif b.endswith('½µ_ƝæịI²µ'): S=b[:-9];s[k]=lambda X:cgrad(np.sqrt(smtok(f(X),S)))**2
        elif b.endswith('µ_ƝæịI²µ'): S=b[:-8];s[k]=lambda X:cgrad(smtok(f(X),S))**2
        else: raise KeyError(k)
        return s[k]
PRE=_P(PRE)
def deslant(X,div=1e6,c0=14):
    """14ŒRḋḋ⁸×ʋ:ȷ6⁸ṙ" : K = sum (r-14)(c-14) X ; row r is rotated left by floor(K (r-14) / div)"""
    X=np.asarray(X);v=np.arange(28)-c0;K=np.einsum('r,c,nrc->n',v,v,X.astype(np.float64));s=np.floor(K[:,None]*v[None]/div).astype(int)
    c=(np.arange(28)[None,None]+s[:,:,None])%28;return np.take_along_axis(X,c,2)
DS={'14ŒRḋḋ⁸×ʋ:ȷ6⁸ṙ"':1e6}
def dsfield(X,n=7,div=1e6,root=True):
    """exact field for slant removal + Z+Ɲ$n¡½µ_ƝæịI²: the leftover shift number is a 29th row with one entry. Missing entries count as 0 under +, are kept raw under - and æị, and roots of negatives are complex."""
    X=np.asarray(X);N=len(X);v=np.arange(28)-14;K=np.einsum('r,c,nrc->n',v,v,X.astype(np.float64));A=np.zeros((N,29,28),np.float32);A[:,:28]=deslant(X,div);A[:,28,0]=np.floor(K*14/div)
    M=np.ones((29,28),bool);M[28,1:]=False
    for _ in range(n): A=A.transpose(0,2,1);M=M.T;A=A[:,:-1]+A[:,1:];M=M[:-1]|M[1:]
    A=np.sqrt(A.astype(np.complex64)) if root else A.astype(np.complex64)
    h,w=M.shape;D=np.zeros((N,h,w),np.complex64);D[:,:-1]=np.where(M[:-1]&M[1:],A[:,:-1]-A[:,1:],A[:,:-1]+A[:,1:]);DM=np.zeros((h,w),bool);DM[:-1]=M[:-1]|M[1:]
    G=np.zeros_like(D);GM=np.zeros((h,w),bool);GM[:,:-1]=M[:,:-1]&M[:,1:];G[:,:,:-1]=(A[:,:,1:]-A[:,:,:-1])*GM[:,:-1]
    return np.where(DM&GM,D+1j*G,np.where(DM,D,G))**2
def dsfeats(X,n=7,tb='⁹×þ5÷⁵ÆS',need=32,div=1e6,root=True):
    out=[]
    for a in range(0,len(X),5000):
        z=dsfield(X[a:a+5000],n,div,root);P=TB[tb](z.shape[1]).astype(np.float32);Q=TB[tb](z.shape[2]).astype(np.float32);P=P[:,:max(1,-(-need//(2*Q.shape[1])))]
        out.append(flat(np.einsum('pa,nab,qb->npq',P.T,z,Q.T,optimize=True)))
    return np.concatenate(out)
