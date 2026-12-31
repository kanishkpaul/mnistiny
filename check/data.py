"""MNIST and three extra test sets. Downloads once into data/ and checks SHA-256.   python check/data.py [all]"""
import gzip,hashlib,io,os,sys,urllib.request,zipfile
import numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));D=os.path.join(ROOT,'data')
M='https://ossci-datasets.s3.amazonaws.com/mnist/';Q='https://raw.githubusercontent.com/facebookresearch/qmnist/main/'
FILES={
'train-images-idx3-ubyte.gz':(M,'440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609'),
'train-labels-idx1-ubyte.gz':(M,'3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c'),
't10k-images-idx3-ubyte.gz':(M,'8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6'),
't10k-labels-idx1-ubyte.gz':(M,'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'),
'qmnist-test-images-idx3-ubyte.gz':(Q,'43fc22bf7498b8fc98de98369d72f752d0deabc280a43a7bcc364ab19e57b375'),
'qmnist-test-labels-idx2-int.gz':(Q,'9fbcbe594c3766fdf4f0b15c5165dc0d1e57ac604e01422608bb72c906030d06'),
'mnist_c.zip':('https://zenodo.org/records/3239543/files/','af9ee8c6a815870c7fdde5af84c7bf8db0bcfa1f41056db83871037fba70e493')}
def get(name):
    """path of a data file, downloaded and checked if it is not there yet"""
    p=os.path.join(D,name);url,want=FILES[name]
    if not os.path.exists(p):
        os.makedirs(D,exist_ok=True);print('downloading',url+name,file=sys.stderr);b=urllib.request.urlopen(url+name).read()
        got=hashlib.sha256(b).hexdigest()
        if got!=want: raise SystemExit(f'{name}: SHA-256 is {got}, expected {want}')
        open(p,'wb').write(b)
    return p
def idx(name,off,kind=np.uint8): return np.frombuffer(gzip.open(get(name)).read(),kind,offset=off)
def load(split='train'):
    """images (n,28,28) uint8 and labels. split: train, test, qmnist50k, shifted, mnist_c"""
    if split in('train','test'):
        k={'train':'train','test':'t10k'}[split];return idx(k+'-images-idx3-ubyte.gz',16).reshape(-1,28,28),idx(k+'-labels-idx1-ubyte.gz',8)
    if split=='qmnist50k':                         # QMNIST test images 10,000 to 59,999: not in MNIST's test set
        return idx('qmnist-test-images-idx3-ubyte.gz',16).reshape(-1,28,28)[10000:],idx('qmnist-test-labels-idx2-int.gz',12,'>i4').reshape(-1,8)[10000:,0].astype(np.uint8)
    if split=='shifted':                           # every MNIST test image moved one pixel left, right, up, down
        x,y=load('test');p=np.pad(x,((0,0),(1,1),(1,1)));return np.concatenate([p[:,1-a:29-a,1-b:29-b] for a,b in((0,1),(0,-1),(1,0),(-1,0))]),np.tile(y,4)
    z=zipfile.ZipFile(get('mnist_c.zip'));g=lambda n:np.load(io.BytesIO(z.read(n)))
    N=sorted({n.split('/')[1] for n in z.namelist() if n.count('/')==2}-{'identity'})      # 15 kinds of damage, 10,000 each
    return np.concatenate([g(f'mnist_c/{k}/test_images.npy').reshape(-1,28,28) for k in N]),np.concatenate([g(f'mnist_c/{k}/test_labels.npy') for k in N]).astype(np.uint8)
if __name__=='__main__':
    for n in FILES:
        if 'all' in sys.argv or n[0]=='t': print(get(n),'ok')
