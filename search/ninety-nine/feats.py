"""fast copy of the front end of immanuelstarlinger/mnist-548 (MIT): 28x28 images -> ny*nx*4 numbers"""
import numpy as np;np.seterr(all='ignore')
J=np.arange(1,29.)
def norm(r):                                   # link 1: mass per row or column -> centred, scaled positions
    w=r/r.sum(1,keepdims=True);c=J-(w@J)[:,None];return c/np.sqrt(np.sqrt((c*c*w).sum(1)))[:,None]
def deskew(X):
    X=X.astype(np.float64);v=norm(X.sum(2));m=X@J;s=np.floor(v*(v*m).sum(1)[:,None]/5//X.sum((1,2))[:,None]).astype(int)
    ix=(np.arange(28)[None,None]+s[:,:,None])%28;return np.take_along_axis(X,ix,2)
def maps(D):
    n=len(D);A=D[:,1:];gx=A[:,:,2:]-A[:,:,:-2];B=D[:,:,1:];gy=B[:,2:]-B[:,:-2]          # 27x26, 26x27
    M=np.zeros((n,4,28,28));M[:,0,:27,:26]=gx*gx;M[:,2,:26,:27]=gy*gy;M[:,3]=D*D
    M[:,1,:26,:26]=gx[:,:26]*gy[:,:,:26];M[:,1,:26,26]=gy[:,:,26];M[:,1,26,:26]=gx[:,26];return M
def feats(X,off=7,div=5,nf=5,batch=5000):
    o=[]
    for a in range(0,len(X),batch):
        D=deskew(X[a:a+batch]);k=np.arange(1,nf+1.)[None,:,None]
        bx=np.sin(k*((norm(D.sum(1))+off)/div)[:,None]);by=np.sin(k*((norm(D.sum(2))+off)/div)[:,None])
        o.append(np.einsum('ncyx,nfx,ngy->ngfc',maps(D),bx,by,optimize=True).reshape(len(D),-1))
    return np.concatenate(o)
