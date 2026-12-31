"""weights -> .jelly file. layout after immanuelstarlinger/mnist-548 (MIT)"""
import sys;sys.path+=['../jelly']
from jl import *
FE='§Ñ×ḋ¥ḋJ$÷5:FS$ṙ"@µ,ZµḊI+2\\€Ɗ€Z€2¦ŒċP€;ḣ1²$ḋþƒ@2Ŀ€F'
def src(w,nf,f,tail='ḋ¢F²ḋ¢ṪM’'):
    assert max(w)<250 and 127 not in w
    return '÷S$µJ_ḋJ$÷²ḋ½½ʋ¥¶SÇ+7÷5×þ%dÆS¶“%s‘s%d*þ€⁵ÆS¶%s%s'%(nf,''.join(J.code_page[b] for b in w),f,FE,tail)
def write(w,nf,f,p): s=src(w,nf,f);b=bytes(J.code_page.index(c) if c!='\n' else 127 for c in s);open(p,'wb').write(b);return len(b)
