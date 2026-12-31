from numpy import*
import re
J=-1j,1
R=[]
S=re.findall(rb'\d\D+',b'0cMDGJCQCUGRMKQDOAJ1aIHINIUI1eEAJaJKJUJuDUJUP2fCBFALFPLMQHUBuBTJUR2eCAHELLJQGsAQGOS2eEAJDOKMTFRBNDOJQO3dDAIDNILJHjHLNQOUISCOC3cEAKDPJFjFJOORTKUA3dEAIDMHKJHjHLLPMUITD3dDAIDNILKGIFJJNOSMUGRB4bDGCKDLIJOaOJOUN4aMFHMBmBMMMRaMMMUM4aFLBlBLLKReNLLUJ5aRBKFGKKPMUISB5bFBLASbFIEiEHKMOSLUGRB6aIHEOCUFTLONMIQD7cBCIBPbPILOIUH7cBDHDNdNLNUMlDLNLS7jBCDcDCJCOcOLNUL7hCCDcDCJCOcOLMUKlGLMKR8dOAJEEJIOMUIQDKHDO8kKFOAJEDKFkFKKOQUJQBKF8mHFCAIFNMHRFUIRKMH9dNAIEDJEJJDNdNLMUL9dNAIEDJEJJDNdNLNSKTD9dMAIDEHGDMdMLLUK')
M=fmax(0,2-abs(r_[:28]-c_[:28]))
for s in S:
 H=reshape([*s[1:]],(-1,2)).T;v=r_[H[0]>96,1,1];H%=32;E=eye(len(v)-2);B=array([b+u/2*(c-a+u*(2*a-5*b+4*c-d+u*(3*b-3*c+d-a)))for j in where(v[1:]<1)[0]for a,b,c,d in[E[[j-1+v[j],j,j+1,j+2-v[j+2]]]]for u in r_[:1:.01]]);D=gradient(B)[0];z=J@H;n=abs(D@z);n*=n<1;n/=sum(n)/32;j=searchsorted(cumsum(n),r_[.5:32]);D=(D.T/n)[:,j];B=B[j].T;H=H-c_[H.mean(1)];P=[linalg.inv(1.7*exp(-abs(z-c_[z])**2/72)+E/4+1+H.T*v@H/99)for v in([2,1],[9,4])]
 for i in X/255:
  I=i.ravel();W=I/sum(I);a,b=gradient(M@i@M);g=a-1j*b;e=32*sum(I)/sum(abs(g));g*=g;O=(M@g@M/(M@abs(g)@M+1)).ravel();q=argwhere(i>-1).T;q=q-c_[q@W];A=c_[D[0]*0]*W
  for k in r_[:1:12j,1]:s=A.sum(1);U=linalg.solve(B*s@B.T+P,((q@A.T-H@B*s)@B.T)[...,None]);Z=J@(H+U[...,0]);w=18*(e*e/88)**k;t=Z@D;m=abs(t);A=exp(-abs(J@q-c_[Z@B])**2/w)*c_[m];r=A.sum(0)*e/pi/w;A*=1+real(O*c_[(t/m)**2]);F=A.sum(0)/mean(m)+.03*w;A*=W/F*80/w/mean(m)
  R+=[sum(U*(P@U))-80*W@log(F)+sum((I-fmin(r,1))**2)/e]
p=[S[k][0]-48for k in reshape(R,(26,-1)).argmin(0)]