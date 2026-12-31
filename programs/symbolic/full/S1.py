# Reads digits by comparing them with pen strokes. No neural network, no stored images. The drawings of H1.py, their points then moved by a search on training images.
# X: uint8 images (n,28,28). p: n answers. Every setting is one of the named constants below; the rest is geometry.
import numpy as np
DRAWINGS={  # digit: its styles. A stroke is a list of points xy on a 10x10 grid (x right, y down); a doubled point is a corner; a comma lifts the pen
0:['31 31 26 28 59 85 86 92 31', '80 50 14 28 57 78 85 50 24', '51 13 05 29 85 93 51', '52 31 25 49 49 78 72 52 40'],
1:['50 59', '24 50 67,49 89', '30 39'],
2:['14 50 60 64 19 19 79', '31 30 82 75 27 18 26 18 78 76', '12 40 80 66 28 27 37 57 88', '01 93 93 07 07 99', '11 50 73 83 39 07 16 44 55 97', '20 41 44 34 27 27 99'],
3:['01 50 53 34 34 86 69 29 08', '20 60 60 34 34 74 69 38 28', '12 50 81 56 43 56 66 49 28', '10 51 63 25 25 67 69 39', '12 50 50 62 34 45 75 58 39', '00 81 81 34 34 56 56 59 09'],
4:['20 15 15 86,60 59', '60 05 05 76,80 59', '00 13 35 72,80 74 69', '30 05 05 56 92,61 79', '10 33 33 74,50 75 79', '20 03 03 74,50 59'],
5:['90 21 21 03 03 64 86 67 17', '60 30 30 34 75 89 59 18 18', '20 04 43 86 68 29 08,21 90', '90 40 22 45 59 59 29', '70 30 31 25 43 66 49 29', '30 34 43 66 48 28,31 90'],
6:['72 23 07 69 66 46 07', '41 14 39 69 78 66 16 39', '00 18 39 89 74 73 37', '81 31 03 29 38 97 47 45', '50 24 17 39 57 46 35'],
7:['00 91 91 38', '00 70 70 49,25 96', '04 10 60 60 29', '12 40 50 84 57 49', '02 10 80 80 39,14 94', '22 10 91 72 35 39'],
8:['82 50 01 34 77 59 37 55 82 82', '60 21 12 34 77 59 36 54 60', '52 30 02 24 87 69 19 25 64 82 52', '70 30 22 44 66 48 37 44 63 70', '81 51 42 33 44 57 28 45 63 90'],
9:['72 31 03 44 72 72 79', '73 60 01 44 54 73 73 79', '81 51 23 65 81 83 69 29', '72 32 03 36 74 72 68', '60 30 22 54 42 60 63 49', '70 10 15 55 64 70 70 67'],}
COPIES=100     # each drawing is redrawn this many times with a shaky hand
SHAKE=1.0       # how far each point moves, in grid steps (standard deviation)
PEN,PENVAR=1.3,.3   # half width of the pen in pixels, and how much it varies between copies
NEAREST=20       # a digit's distance is the mean over its nearest copies
ZONES=((5,.8,.85,1.),(2,1.2,1.2,.6))   # fine and coarse grid: zones a side, spacing and reach (in standard deviations of the ink), loudness
DIRS=8          # stroke edges are sorted into this many directions
MINWIDTH=12     # smallest ink variance across, in pixels squared, so that a 1 is not blown up to full width
HOLLOW=(2,1.3,1.5,.35)   # the same four numbers for hollows: background with ink on all sides, or on all sides but one
FIELD=2.7       # hollows are looked for within this many standard deviations
BOLD=1.5        # ink is multiplied by this before looking for hollows, so that faint strokes still close a loop
tent=lambda z:np.maximum(0,1-abs(z))
def draw(s,rng):
    "one shaky copy of a drawing as a 28x28 picture"
    C=[]
    for t in s.split(','):
        P=np.array([[int(c) for c in q] for q in t.split()],float);Q=P+rng.normal(0,SHAKE,P.shape)
        for i in range(len(P)): Q[i]=Q[(P==P[i]).all(1).argmax()]   # points typed twice stay together
        Q=Q[[0,*range(len(Q)),-1]];u=np.arange(12)[:,None]/12
        C+=[b+u*((c-a)/2+u*(a-2.5*b+2*c-d/2+u*(1.5*b-1.5*c+(d-a)/2))) for a,b,c,d in zip(Q,Q[1:],Q[2:],Q[3:])]+[Q[-1:]]   # smooth curve through the points
    C=np.concatenate(C);r=max(.6,PEN+PENVAR*rng.normal());a,b=C.min(0),C.max(0);C=(C-(a+b)/2)*20/max((b-a).max(),1e-6)+13.5;g=np.arange(28)
    return 255*np.clip(r+.5-np.sqrt(((C[:,None,None,0]-g)**2+(C[:,None,None,1]-g[:,None])**2).min(0)),0,1)
def look(X):
    "what is measured: edge directions by zone, and hollows by zone, after removing slant, size and position"
    out=[]
    for i in range(0,len(X),500):
        p=np.asarray(X[i:i+500],np.float32);n=len(p);y,x=np.mgrid[:28,:28].astype(np.float32);S=lambda a:(p*a).sum((1,2))[:,None,None];M=np.maximum(S(1),1)
        mx,my=S(x)/M,S(y)/M;x,y=x-mx,y-my;xx,xy,yy=S(x*x)/M,S(x*y)/M,np.maximum(S(y*y)/M,1);sl=xy/yy;sx,sy=np.sqrt(np.maximum(xx-xy*sl,MINWIDTH)),np.sqrt(yy)
        q=np.pad(p,((0,0),(1,1),(1,1)));dx=q[:,1:-1,2:]-q[:,1:-1,:-2];dy=q[:,2:,1:-1]-q[:,:-2,1:-1];gx,gy=dx*sx,(dy+sl*dx)*sy
        a=np.arctan2(gy,gx)%(2*np.pi)*DIRS/(2*np.pi);k=(a[...,None]-np.arange(DIRS))%DIRS;A=np.hypot(gx,gy)[...,None]*tent(np.minimum(k,DIRS-k));f=[]
        centres=lambda G,st:(np.arange(G)-(G-1)/2)*st
        for G,st,reach,loud in ZONES:
            c=centres(G,st);v=tent(((y/sy)[:,None,:,0]-c[:,None])/reach);h=tent((((x-sl*y)/sx)[:,None]-c[:,None,None])/reach)
            F=np.einsum('nyxk,niy->niyxk',A,v,optimize=True);F=np.einsum('niyxk,njyx->nijk',F,h,optimize=True).reshape(n,-1);f.append(loud*np.sqrt(F/np.maximum(F.sum(1,keepdims=True),1e-6)))
        G,st,reach,loud=HOLLOW;t=((np.arange(24)+.5)/12-1)*FIELD;v=t[None,:,None]*sy;xs=np.clip(t*sx+sl*v+mx,0,26.99);ys=np.clip(np.broadcast_to(v+my,xs.shape),0,26.99)
        a,b=xs.astype(int),ys.astype(int);fx,fy=xs-a,ys-b;N=np.arange(n)[:,None,None];I=np.minimum(((p[N,b,a]*(1-fx)+p[N,b,a+1]*fx)*(1-fy)+(p[N,b+1,a]*(1-fx)+p[N,b+1,a+1]*fx)*fy)/255*BOLD,1)
        m=np.maximum.accumulate;side=[m(I,2),m(I[:,:,::-1],2)[:,:,::-1],m(I,1),m(I[:,::-1],1)[:,::-1]];T=tent((t-centres(G,st)[:,None])/reach)
        for k in range(5):      # 0: ink on all four sides; 1 to 4: open to the left, right, top, bottom
            w=1-I
            for j in range(4): w=w*(1-side[j] if k==j+1 else side[j])
            f.append(loud*np.sqrt(np.einsum('nyx,iy,jx->nij',w,T,T,optimize=True).reshape(n,-1)/144))
        out.append(np.concatenate(f,1).astype(np.float32))
    return np.concatenate(out)
rng=np.random.default_rng(0)
C={d:look(np.stack([draw(s,rng) for s in S for _ in range(COPIES)])) for d,S in DRAWINGS.items()}
F=look(X);near=[]
for d in range(10):
    D=(F*F).sum(1)[:,None]+(C[d]**2).sum(1)-2*F@C[d].T;near.append(np.partition(D,NEAREST-1,1)[:,:NEAREST].mean(1))
p=np.argmin(near,0)
