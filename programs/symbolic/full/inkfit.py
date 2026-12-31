"""Reads handwritten digits by redrawing them. No trained weights: every number is a point of a pen drawing or a setting named below.
Each drawing is laid over the ink, bent until it explains the ink, and drawn again. The digit whose drawing explains the ink best with the
least bending is the answer. In: X, uint8 images (n,28,28). Out: p, n digits. Every image is read on its own.

A drawing is (digit, strokes). A stroke is a list of points (x to the right, y down, grid 0..20) joined by a smooth curve. The same point in two
strokes is one point, so strokes stay joined there and the pen may turn a corner. A stroke that ends where it began is a closed loop.

How it was made: the drawings and settings were typed as text; no program proposed or chose a value. They were picked by looking at training
images, their labels and the training accuracy, so this is not free of data. The test images were not used.
"""
import numpy as np
DRAW=[
(0,[[(9,0),(3,3),(1,10),(3,17),(8,20),(14,17),(16,10),(14,3),(9,0)]]),
(0,[[(12,2),(6,3),(2,9),(2,16),(6,20),(12,17),(16,10),(14,3),(9,0)]]),
(1,[[(8,0),(8,7),(8,13),(8,20)]]),
(1,[[(4,5),(8,0)],[(8,0),(8,10),(8,20)]]),
(1,[[(4,4),(9,0)],[(9,0),(9,10),(9,20)],[(3,20),(9,20),(15,20)]]),
(2,[[(2,5),(5,1),(11,0),(15,5),(12,11),(7,16),(1,20)],[(1,20),(9,19),(17,20)]]),
(2,[[(4,3),(9,0),(14,3),(13,10),(7,17),(2,18),(2,13),(8,13),(12,17),(17,18)]]),
(2,[[(2,4),(7,0),(11,4),(9,11),(6,16)],[(0,18),(6,16),(18,14)]]),
(2,[[(4,4),(9,0),(14,3),(12,10),(5,19),(1,17),(3,13),(9,14),(14,16)]]),
(3,[[(4,2),(10,0),(14,3),(9,8)],[(9,8),(13,11),(12,17),(6,20),(0,19)]]),
(3,[[(3,3),(8,0),(13,3),(11,8),(7,9)],[(7,9),(13,11),(14,16),(8,20),(2,18),(2,14)]]),
(3,[[(4,2),(10,0),(15,3),(5,9)],[(5,9),(14,9),(17,14),(10,19),(0,20)]]),
(3,[[(6,4),(12,0),(16,3),(12,8),(8,9)],[(8,9),(13,12),(11,18),(5,20),(1,17)]]),
(3,[[(4,3),(8,0),(12,3),(10,7),(7,9)],[(7,9),(11,11),(12,15),(8,20),(3,19)]]),
(3,[[(3,3),(8,0),(13,3),(11,8),(6,10),(5,8),(9,9),(14,13),(12,18),(6,20),(1,17)]]),
(4,[[(3,1),(2,6),(3,10),(8,11),(14,9)],[(14,0),(14,9),(13,20)]]),
(4,[[(12,0),(7,5),(1,12)],[(1,12),(12,12),(17,12)],[(12,0),(12,12),(12,20)]]),
(4,[[(5,0),(1,11)],[(1,11),(11,11),(17,10)],[(13,4),(11,11),(9,20)]]),
(4,[[(9,0),(6,4),(2,9)],[(2,9),(10,9),(13,9)],[(9,0),(10,9),(11,20)]]),
(4,[[(6,0),(1,12)],[(1,12),(12,12),(19,12)],[(12,5),(12,12),(11,20)]]),
(5,[[(17,0),(10,1),(6,5),(10,10),(12,15),(8,20),(1,18)]]),
(5,[[(16,0),(8,1),(4,7),(10,8),(14,13),(9,20),(2,18)]]),
(5,[[(5,1),(11,1),(18,0)],[(5,1),(4,8)],[(4,8),(10,7),(14,12),(11,18),(6,20),(1,17)]]),
(5,[[(15,0),(6,1)],[(6,1),(5,8)],[(5,8),(11,8),(14,13),(9,20),(2,18),(1,14)]]),
(6,[[(8,0),(4,7),(2,14),(5,20),(11,19),(13,14),(8,12),(3,16)]]),
(6,[[(10,0),(5,5),(2,12),(4,18),(9,20),(13,16),(11,12),(6,12),(3,15)]]),
(7,[[(1,2),(8,2),(15,1)],[(15,1),(11,8),(8,14),(7,20)]]),
(7,[[(1,2),(8,2),(15,1)],[(15,1),(9,10),(5,20)],[(4,10),(9,10),(14,10)]]),
(7,[[(1,2),(7,3),(13,3)],[(13,3),(13,11),(12,20)],[(3,11),(13,11),(18,11)]]),
(7,[[(1,9),(3,2)],[(3,2),(9,2),(14,2)],[(14,2),(13,11),(11,20)]]),
(7,[[(2,7),(3,2)],[(3,2),(9,2),(14,2)],[(14,2),(12,11),(10,20)],[(6,11),(12,11),(17,10)]]),
(8,[[(14,3),(9,0),(4,4),(8,9),(12,14),(8,20),(3,16),(7,10),(14,3)]]),
(8,[[(10,10),(14,5),(9,0),(3,4),(5,10)],[(5,10),(10,10),(16,14),(9,20),(1,16),(5,10)]]),
(8,[[(9,3),(4,2),(4,6),(8,10),(11,15),(7,20),(4,15),(8,10),(15,1)]]),
(8,[[(7,12),(2,5),(8,0),(13,5),(7,12),(5,17),(8,20),(10,17),(7,12)]]),
(8,[[(14,1),(8,0),(3,4),(8,9),(13,15),(8,20),(3,16),(8,10),(12,6)]]),
(9,[[(13,3),(8,0),(3,4),(4,9),(9,9),(13,3)],[(13,3),(12,11),(11,20)]]),
(9,[[(13,3),(8,0),(3,4),(4,9),(9,9),(13,3)],[(13,3),(13,11),(10,18),(3,19)]]),
(9,[[(12,3),(8,0),(4,3),(6,7),(12,3)],[(12,3),(11,11),(10,20)]]),
]
BEADS=32    # beads along a drawing
ROUNDS=12   # rounds of laying the drawing over the ink
START=4.    # bead width in the first round, pixels
END=.8      # smallest bead width in the last round, pixels
PEN=.32     # bead width in the last round as a share of the pen width measured in the image
ALONG=.8    # how much the direction of a stroke counts when ink is given to beads
STRAY=.05   # share of ink that may belong to nothing
FACTS=40.   # how many independent pieces of evidence the ink of one image is worth
SHIFT=1.    # free moves of a whole drawing, in pixels at its rim: shift,
WIDEN=2.    # wider or narrower,
LEAN=4.     # slant,
TILT=1.     # tilt of the horizontals,
TALLER=1.5  # taller or shorter
BEND=1.3    # size of a bend, pixels
REACH=6.    # distance over which points bend together, pixels
WOBBLE=.5   # free wobble of a single point, pixels
REDRAW=.6   # weight of the difference between the image and the drawing drawn again with the measured pen

def prepare(strokes):
    """points H, beads = B @ points, stroke directions = D @ points, stiffness P for x and y, bead spacing"""
    pts=[];S=[]
    for s in strokes:
        pts+=[q for q in dict.fromkeys(s) if q not in pts];S.append([pts.index(q) for q in s])
    k=len(pts);H=np.array(pts,float);B=[];D=[];step=[]
    for s in S:
        n=len(s);P=np.eye(k)[s];u=np.linspace(0,n-1,40*(n-1)+1);i=np.minimum(u.astype(int),n-2);t=(u-i)[:,None]
        P=np.vstack([P[-2],P,P[1]] if s[0]==s[-1] else [2*P[0]-P[1],P,2*P[-1]-P[-2]]);a,b,c,d=(P[i+j] for j in range(4))
        B.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t**2+(3*b-a-3*c+d)*t**3));D.append(.5*(c-a)+(2*a-5*b+4*c-d)*t+1.5*(3*b-a-3*c+d)*t**2)
        step+=[0,*np.hypot(*np.diff(B[-1]@H,axis=0).T)]
    B=np.vstack(B);D=np.vstack(D);L=np.cumsum(step);j=np.searchsorted(L,(np.arange(BEADS)+.5)/BEADS*L[-1])
    scale=20/np.ptp(B@H,axis=0).max();B=B[j];D=D[j];H=(H-(B@H).mean(0))*scale;x,y=H.T/10
    G=BEND**2*np.exp(-((H[:,None]-H)**2).sum(2)/2/REACH**2)+WOBBLE**2*np.eye(k)+SHIFT**2
    out=[np.zeros((12,2)),np.zeros((BEADS,12)),np.zeros((BEADS,12)),np.array([np.eye(12)]*2)]
    out[0][:k]=H;out[1][:,:k]=B;out[2][:,:k]=D
    out[3][0,:k,:k]=np.linalg.inv(G+WIDEN**2*np.outer(x,x)+LEAN**2*np.outer(y,y))
    out[3][1,:k,:k]=np.linalg.inv(G+TILT**2*np.outer(x,x)+TALLER**2*np.outer(y,y))
    gap=np.median(np.hypot(*np.diff(B@H,axis=0).T))
    return [z.astype(np.float32) for z in out]+[np.float32(gap)]

H,B,D,P,GAP=(np.stack(z) for z in zip(*[prepare(s) for _,s in DRAW]));DIGIT=np.array([d for d,_ in DRAW])
turn=lambda z:z.swapaxes(-1,-2)
at=lambda A,v:(A@v[...,None])[...,0]          # beads or directions for points v

def smooth(z):
    z=np.pad(z,((0,0),(1,1),(1,1)));z=z[:,:-2]+2*z[:,1:-1]+z[:,2:];return (z[:,:,:-2]+2*z[:,:,1:-1]+z[:,:,2:])/16

def measure(X):
    """ink, stroke direction at every pixel, pixel positions counted from the centre of the ink, spread of the ink, pen width"""
    I=X.astype(np.float32)/255;W=I/I.sum((1,2),keepdims=True);r=np.arange(28,dtype=np.float32)
    x=r-(W.sum(1)*r).sum(1)[:,None];y=r-(W.sum(2)*r).sum(1)[:,None]
    vx=(W.sum(1)*x**2).sum(1);vy=(W.sum(2)*y**2).sum(1);vxy=((W@x[...,None])[...,0]*y).sum(1)
    q=np.pad(smooth(I),((0,0),(1,1),(1,1)));dx=(q[:,1:-1,2:]-q[:,1:-1,:-2])/2;dy=(q[:,2:,1:-1]-q[:,:-2,1:-1])/2
    c,s,t=(smooth(smooth(z)) for z in(dy*dy-dx*dx,-2*dx*dy,dx*dx+dy*dy));pen=2*I.sum((1,2))/np.sqrt(dx*dx+dy*dy).sum((1,2))   # 2 * area / outline
    first=lambda k:np.clip((I.sum(k)>0).argmax(1)-1,0,6)[:,None]+np.arange(22);i,j=first(2),first(1)          # digits fit 20x20: keep a 22x22 window
    cut=lambda z:np.take_along_axis(np.take_along_axis(z,i[:,:,None],1),j[:,None,:],2)[:,None]
    return cut(I),cut(W),cut(c/(t+1e-3)),cut(s/(t+1e-3)),np.take_along_axis(x,j,1)[:,None,None],np.take_along_axis(y,i,1)[:,None,None],vx,vy,vxy,pen

def read(X):
    """cost of every drawing for every image"""
    I,W,c,s,x,y,vx,vy,vxy,pen=measure(X);n=len(X);e=lambda z:z[:,None,None,None]
    # start: lean and stretch the drawing so that its spread matches the spread of the ink
    hx,hy=H[...,0],H[...,1];bx,by=at(B,hx),at(B,hy);Vx=(bx*bx).mean(1);Vy=(by*by).mean(1);m=(bx*by).mean(1)/Vy
    d=np.sqrt(vy[:,None]/Vy);b=vxy[:,None]/(d*Vy);a=np.sqrt(np.maximum(vx[:,None]-b*b*Vy,.3)/(Vx-m*m*Vy+.3))
    Yx=a[...,None]*(hx-m[:,None]*hy)+b[...,None]*hy;Yy=d[...,None]*hy
    rest=np.sqrt(at(D,hx)**2+at(D,hy)**2);Px,Py=P[:,0],P[:,1];fx,fy=at(Px,hx),at(Py,hy);end=e(np.maximum(END,PEN*pen))
    def lay(w):
        """beads of width w: how much ink the drawing expects at each pixel"""
        tx,ty=at(D,Yx),at(D,Yy);q=tx*tx+ty*ty;long=np.sqrt(q)/rest;share=(long/long.mean(-1,keepdims=True))[...,None];q=q+1e-6
        C=((tx*tx-ty*ty)/q)[...,None];S=(2*tx*ty/q)[...,None];gx=np.exp(-(x-at(B,Yx)[...,None])**2/(2*w*w));gy=np.exp(-(y-at(B,Yy)[...,None])**2/(2*w*w))
        ey=gy*share/(2*np.pi*BEADS*w*w);t=turn(ey);F=t@gx+ALONG*(c*(t@(gx*C))+s*(t@(gx*S)))
        return C,S,gx,gy,ey,long,F*(1-STRAY)+STRAY/400
    for k in range(ROUNDS):
        w=START*(end/START)**(k/(ROUNDS-1));C,S,gx,gy,ey,_,F=lay(w);R=W/F*(1-STRAY);Rt=turn(R)
        U=(ey@R+ALONG*(C*(ey@(R*c))+S*(ey@(R*s))))*gx;V=(gx@Rt+ALONG*(C*(gx@turn(R*c))+S*(gx@turn(R*s))))*ey    # ink given to each bead
        g=FACTS/(w*w)[...,0];A=(turn(B)*(U.sum(-1)*g)[...,None,:])@B
        Yx=np.linalg.solve(A+Px,(at(turn(B),(U*x).sum(-1)*g)+fx)[...,None])[...,0];Yy=np.linalg.solve(A+Py,(at(turn(B),(V*y).sum(-1)*g)+fy)[...,None])[...,0]
    C,S,gx,gy,ey,long,F=lay(end);miss=-(W*np.log(F)).sum((-1,-2));ux,uy=Yx-hx,Yy-hy
    bend=((ux*at(Px,ux)).sum(-1)+(uy*at(Py,uy)).sum(-1))/2
    again=np.minimum(e(pen)*(turn(gy)@(gx*(long*GAP[:,None])[...,None]))/(2*np.pi*end*end),1)       # the bent drawing drawn with the measured pen
    return FACTS*miss+bend+REDRAW*((I-again)**2).sum((-1,-2))/pen[:,None]

X=np.asarray(X).reshape(-1,28,28)
cost=np.concatenate([read(X[i:i+20]) for i in range(0,len(X),20)])
score=np.stack([cost[:,DIGIT==d].min(1) for d in range(10)],1)
p=score.argmin(1)
