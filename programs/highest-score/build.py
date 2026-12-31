"""Makes the file `w` that three.py reads: downloads three published networks and packs their weights at about 5 bits each.
The networks belong to An, Lee, Park, Yang and So (2020), https://github.com/ansh941/MnistSimpleCNN. That repository states no licence,
so they are not included here.   python highest-score/build.py"""
import hashlib,lzma,os,urllib.request,torch,numpy as np
H=os.path.dirname(os.path.abspath(__file__));U='https://raw.githubusercontent.com/ansh941/MnistSimpleCNN/07c981fd0bc2254e64665f084fb966cccc8e7eb4/logs/'
NETS={'modelM3':'552f202c34170b46de5074b78ba2d889b9b3af2ed3a6df33a7d6b01ab038e4dc','modelM5':'fbccc5d0347ef4f029311ae80ab26fef8a425ac68becfc3f141c46f797644183','modelM7':'1f79bb9446e437179dd77123ccbc9fe4e8c7db57d3a9a04cf7cbe8ce1ca5354b'}
WANT='a1276abb904d1a86f525871268bdfe54785a540b442eefd85d9eea51831ef6ea'
def net(n):
    p=f'{H}/networks/{n}.pth'
    if not os.path.exists(p): os.makedirs(H+'/networks',exist_ok=True);print('downloading',n);b=urllib.request.urlopen(f'{U}{n}/model000.pth').read();open(p,'wb').write(b)
    if hashlib.sha256(open(p,'rb').read()).hexdigest()!=NETS[n]: raise SystemExit(p+' is not the expected file')
    return torch.load(p,map_location='cpu',weights_only=True)
L=15;A=[];B=[]                                   # every weight becomes a whole number from -15 to 15 times one scale per row
for n in NETS:
    s=net(n);m=1
    while f'conv{m}.weight' in s: m+=1
    for l in[f'conv{i}' for i in range(1,m)]+['fc1']:
        w=s[l+'.weight'].float();b=l+'_bn.'
        if l=='fc1': c=s[f'conv{m-1}.weight'].shape[0];h=round((w.shape[1]/c)**.5);w=w.view(10,h,h,c).permute(0,3,1,2).contiguous()     # last layer as a convolution
        v=w.reshape(len(w),-1);g=(s[b+'weight']/(s[b+'running_var']+1e-5)**.5).float();best=None       # batch normalisation folded into scale and offset
        for c in(1,.8,.65,.5,.4,.3):              # clipping point with the smallest squared error
            q=v.abs().amax(1,keepdim=True)*c/L;z=(v/q).round().clamp(-L,L);e=((z*q-v)**2).sum(1,keepdim=True)
            if best is None: best=[e,z,q]
            else: t=e<best[0];best=[torch.where(t,x,y) for x,y in zip((e,z,q),best)]
        A.append(best[1].to(torch.int8).numpy().tobytes());B+=[(best[2][:,0]*g).half().numpy(),(s[b+'bias']-s[b+'running_mean']*g).half().numpy()]
raw=b''.join(A)+np.concatenate(B).tobytes();z=lzma.compress(raw,preset=9|lzma.PRESET_EXTREME);open(H+'/w','wb').write(z)
h=hashlib.sha256(raw).hexdigest();print('w:',len(z),'bytes.',"same contents as the scored file" if h==WANT else 'CONTENTS DIFFER: '+h)
