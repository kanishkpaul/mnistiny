from numpy import*
y,x=mgrid[-14:14,-14:14]
T=lambda z:fmax(0,1-abs(z))
g=ogrid[-2:3,:1,:1][0]
def f(I):e=lambda q:sum(q*I)/sum(I);v=y-e(y);V=e(v*v)**.5;v/=V;h=x-e(x);s=e(h*v);h-=s*v;b,a=gradient(I);U=(e(h*h)+V)**.5;z=a*(U+s*1j)+b*V*1j;F=einsum('kyx,iyx,jyx',abs(z)*T((angle(z)*4/pi-ogrid[:8,:1,:1][0])%8-4),T(v/.8-g),T(h/U/.8-g)).ravel();return(F/sum(F))**.5
A=[]
random.seed(0)
for s in b'''F*#0Oah[FxFOx <[TwxF]@@jY1x(##sydcxd((""TkYxP+%EaK%xnnEx[< @aO/Af[xfF!AffcxZ2"0OkgP*x*FOy1mxFfU08bvxdd@@jY1xPsyPOxd<*6VbO'x<"%EbV8%xnnEy-ixd< @aO/Adxe< 6^eecxP!;aqPx2Ox <[U:'%Cwx <\\T6TkO%x"7^yd^Ox("@`X1y(nx($;bjK%x!ddExZ2 6kY'%TfZxfF!AfiY1xP4-:Oa^H2xFOxee''wx(FS@@WD'x($Lfydcxn2,JaN'xd<#&OkU.x 2ZfKExP2*@VD/@SPxZ4#7\\dExF*#0Oah[Fx*FOy1mx(F\\UD'.Mux<R@6KaN'x!,^yZ^mxZ2*-AVN1xF+$;MA.x!ddEy,hxeF*6VN08SnxP2*6IPSExZ2"0OkgP*x2Ox(<HAwxPP66`bEx2""^yPOx26J`N'y2nxP+%EaK%xdeA;x[< @aO/Af[xP2+6HPPY'''.split(b'x')*100:
 K=random.normal(mgrid[:10,:12].T)@[1j,1];C=[]
 for t in s.split(b'y'):C=r_[C,interp(r_[:len(t):.1],r_[:len(t)],take(K,[*t]))]
 C=c_[C]-mean(C);A+=[f(T(abs(C[...,None]*12/abs(C).max()-x-1j*y).min(0)/1.8))]
p=[sum(sort(reshape(A@f(i),(-1,10)),0)[-40:],0).argmax()for i in X]