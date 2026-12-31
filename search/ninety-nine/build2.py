"""second layout: weight rows as separate strings, table in power-first order, output weights shared with the first string"""
from build import *
def src2(ch,nf,tail='ḋ¢F²ḋ¢M’'):
    assert all(b<250 and b!=127 for c in ch for b in c)
    return '÷S$µJ_ḋJ$÷²ḋ½½ʋ¥¶SÇ+7÷5×þ%dÆS¶%s‘*þ⁵ÆS¶%s%s'%(nf,''.join('“'+''.join(J.code_page[b] for b in c) for c in ch),FE,tail)
def write2(ch,nf,p): b=bytes(J.code_page.index(x) for x in src2(ch,nf));open(p,'wb').write(b);return len(b)
def pred2(F6,nf,ch):
    F=F6[:,:nf,:nf].reshape(len(F6),-1);c=len(ch);C=np.array([[np.sin(float(b**k)) for k in range(1,11)] for b in range(250)])
    h=np.stack([F[:,:len(w)]@C[np.array(w)] for w in ch],2).reshape(len(F),-1);o=C[np.array(ch[0])][:10*c];return ((h*h)[:,:len(o)]@o).argmax(1)
