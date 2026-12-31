from numpy import*
y,x=mgrid[:28,:28]
def f(I):I=I/sum(I);e=lambda q:sum(q*I);v=y-e(y);V=e(v*v)**.5;v/=V;h=x-e(x);s=e(h*v);h-=s*v;U=(e(h*h)+V*V/5)**.5;b,a=gradient(I);z=a*(U+s*1j)+b*V*1j;F=[sum(fmax(real(z*1j**(q/2))-.7*abs(z),0)*4**-abs(1.25*(h/U+v*1j)+2+2j-q%5-q//40*1j)**2)for q in r_[:200]];return(F/sum(F))**.5
W=[f(any([abs(p-x-1j*y)<2for p in interp(r_[:7:.1],r_[:8],s%10*2+s*.2j+4+2*exp(1j*t*s))],0))for t in r_[:50]for s in reshape([*b'#4QqjN/#!!!!!!!}3"/Vyehv&Jb~zn$$$PYV$}&& GLl~nZztXTe\'VSXV|%!3Il}e0:::#=T:#4QqjN/########} #9Vrdhm3"9ILl}e=HM%&&!RVu|e  [{ubUe=====&|/"3k}f:/00"3IM0%!Gpsb:$!!!!!!!}333"/Lx"8IUksy!!!!GM%~\' GJatzn&&"Q}lV\\$}&!3k{eJ0$!4IA$B|'],(30,8))]
p=[bincount(argsort(W@f(i))[-7:]%10).argmax()for i in X]