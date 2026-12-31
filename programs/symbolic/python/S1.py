from numpy import*
y,x=mgrid[-14:14,-14:14]
T=lambda z:fmax(0,1-abs(z))
g=ogrid[-2:3,:1,:1][0]
def f(I):e=lambda q:sum(q*I)/sum(I);v=y-e(y);V=e(v*v)**.5;v/=V;h=x-e(x);s=e(h*v);h-=s*v;b,a=gradient(I);U=(e(h*h)+V)**.5;z=a*(U+s*1j)+b*V*1j;F=einsum('kyx,iyx,jyx',abs(z)*T((angle(z)*4/pi-ogrid[:8,:1,:1][0])%8-4),T(v/.8-g),T(h/U/.8-g)).ravel();return(F/sum(F))**.5
A=[]
random.seed(0)
for s in b'33.0Oijp3xFOx"FPT\'\'cxFI66jY1x(##jyPOxn))TjW%x\\+YVBxoo:xfF6aO9Kffx\\3@\\\\cxdF"0MbiF,x,FWyEmx32f_/&.&b`x(PP66^Y:0xP`ydOxP226_mO&&x=";YbV$;xZZEy-txP) 6aO8JPx]P@J]]cxG!1iqGx2;x <dV0/9Mlx FeL?LVE0x!7\\yd^Yx(?jX1y)nx&;m^]9xPP1xH2,kY\'-TfHxeG+UegY1xH3-EEb\\H<xFOxqqwxGS--WY;x2LpyQcxn<*AOO1xe31:uCAx <FhMExZ2*@VD9@SZx\\48^\\Xx33.0Oijp3x,FWyEmxF]g;$@Kux FFR6A_N;x55^yF_cxZ23-?VE1xF,%;MB7xdd;y"rxeG>5@M0ASnxP2*J>PSExdF"0MbiF,x2;x(=@6//wxee66LLOx(^yFOx26?VD0y3nx\\+YVBx*o\\7;xfF6aO9KffxZ#KTZZW'.split(b'x')*100:
 K=random.normal(mgrid[:10,:12].T)@[1j,1];C=[]
 for t in s.split(b'y'):C=r_[C,interp(r_[:len(t):.1],r_[:len(t)],take(K,[*t]))]
 C=c_[C]-mean(C);A+=[f(T(abs(C[...,None]*12/abs(C).max()-x-1j*y).min(0)/1.8))]
p=[sum(sort(reshape(A@f(i),(-1,10)),0)[-40:],0).argmax()for i in X]