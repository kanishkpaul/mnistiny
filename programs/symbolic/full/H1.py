# Reads digits by comparing them with pen strokes typed as text. No weights, no training, no stored images. No program chose a value; drawings and constants were picked by accuracy on training images.
# X: uint8 images (n,28,28). p: n answers. Every setting is one of the named constants below; the rest is geometry.
import numpy as np
DRAWINGS={  # digit: its styles. A stroke is a list of points xy on a 10x10 grid (x right, y down); a doubled point is a corner; a comma lifts the pen
0:['50 22 15 28 59 77 84 71 50', '70 30 14 28 59 87 83 60 22', '60 13 06 39 77 93 60', '60 32 25 38 59 77 74 52 30'],
1:['50 59', '22 50 59,29 89', '30 59'],
2:['12 40 71 64 09 09 99', '11 50 82 65 28 09 06 36 78 98', '12 40 71 65 38 19 17 47 99', '11 81 81 19 19 99', '20 50 72 65 48 19 07 26 57 97', '20 40 52 45 09 09 99'],
3:['11 50 73 44 44 86 69 29 08', '10 80 80 44 44 86 69 29 08', '12 40 72 64 34 64 87 59 17', '20 50 63 44 44 67 48 19', '10 40 62 44 34 55 77 58 19', '00 60 60 34 34 76 78 49 08'],
4:['20 15 15 95,80 79', '60 05 05 95,60 59', '10 14 35 74,80 74 59', '20 04 16 56 82,80 79', '10 13 24 74,70 74 89', '30 14 14 74,60 59'],
5:['80 20 20 14 14 64 87 69 08', '80 40 22 34 66 78 59 19 08', '20 14 44 76 68 29 08,20 90', '90 30 24 54 77 58 19', '70 30 22 25 45 66 58 29', '30 34 54 76 58 19,30 90'],
6:['60 23 17 49 77 55 17', '40 14 17 49 78 66 36 17', '20 16 39 78 86 55 17', '80 40 15 18 59 87 65 26', '50 23 16 39 57 45 26'],
7:['00 90 90 49', '00 90 90 49,25 85', '13 10 80 80 49', '12 30 70 82 55 49', '13 10 80 80 49,24 84', '02 10 80 81 45 39'],
8:['71 40 12 44 77 59 27 45 82 71', '80 40 12 44 77 59 27 45 80', '70 30 12 34 87 69 19 17 64 82 70', '60 30 22 44 66 48 27 44 63 60', '81 50 22 34 66 58 28 36 63 90'],
9:['82 50 13 45 82 82 79', '81 40 12 34 74 81 81 79', '82 50 13 45 82 85 69 29', '70 32 15 35 72 80 49', '60 30 22 34 53 60 63 49', '60 30 23 34 52 60 60 69'],}
COPIES=100     # each drawing is redrawn this many times with a shaky hand
SHAKE=1.0       # how far each point moves, in grid steps (standard deviation)
PEN,PENVAR=1.3,.3   # half width of the pen in pixels, and how much it varies between copies
NEAREST=40       # a digit's distance is the mean over its nearest copies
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
