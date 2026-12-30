"""Original network and original protocol (4 windows, train-only channel stats, AdamW 2e-4, cosine 25, inner nine-class macro-F1 selection),
with fixed seeding. usage: base_train.py SPLIT SEED. Window order/augmentation as port2.py."""
import sys,json,os,time;sys.path.insert(0,'./scripts')
import numpy as np,torch,torch.nn.functional as Fn;from nets import *;from sklearn.metrics import f1_score
torch.set_num_threads(1);D='./data/';sp,seed=sys.argv[1],int(sys.argv[2]);out=f'./runs/{sp}__base__s{seed}.npz'
if os.path.exists(out):sys.exit()
k=np.load(D+'k.npy');y=k[:,1];tid=[f'Subject_{a}/{b}/Trial_{c}' for a,b,c,_ in k];ix={t:i for i,t in enumerate(tid)};S=json.load(open(D+sp+'.json'))
tr,va,te=[np.array([ix[t] for t in S[q]]) for q in('train','inner_val','test')]
I,E=np.load(D+'o_imu.npy',mmap_mode='r'),np.load(D+'o_emg.npy',mmap_mode='r')
def st(A):q=np.asarray(A[tr],np.float64);return q.mean((0,1,3))[:,None].astype('f4'),(q.std((0,1,3))[:,None]+1e-6).astype('f4')
mi,si=st(I);me,se=st(E)
def get(w):return torch.tensor((I[w//4,w%4]-mi)/si),torch.tensor((E[w//4,w%4]-me)/se)
torch.manual_seed(seed);np.random.seed(seed);net=Baseline();opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=1e-4);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,25);W=[]
for c,n in enumerate((3,2,2,9)):
    b=y[tr];b=[b//3,(b%3!=0)*1,b[b%3!=0]%3-1,b][c];cn=np.bincount(b,minlength=n);W.append(torch.tensor(cn.sum()/(n*np.maximum(cn,1)),dtype=torch.float32))
def pred(ii):
    net.eval();P=[];w=np.repeat(ii*4,4)+np.tile(np.arange(4),len(ii))
    with torch.no_grad():
        for i in range(0,len(w),128):P.append(torch.cat([v.softmax(1) for v in net(*get(w[i:i+128]))],1).numpy())
    return np.concatenate(P)
trw=np.repeat(tr*4,4)+np.tile(np.arange(4),len(tr));best=-1;t0=time.time()
for ep in range(25):
    net.train();p=np.random.permutation(trw)
    for i in range(0,len(p),32):
        w=p[i:i+32];a,b=get(w);a+=torch.randn_like(a)*.02;b+=torch.randn_like(b)*.02;t=torch.tensor(y[w//4]);o=net(a,b);wr=t%3!=0
        ce=lambda j,q,v:Fn.cross_entropy(q,v,weight=W[j],label_smoothing=.05)
        l=ce(0,o[0],t//3)+ce(1,o[1],wr.long())+ce(3,o[3],t)
        if wr.any():l=l+ce(2,o[2][wr],t[wr]%3-1)
        opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
    sch.step();P=pred(va);f=f1_score(np.repeat(y[va],4),P[:,7:].argmax(1),average='macro')
    if f>=best:best=f;keep={a:b.clone() for a,b in net.state_dict().items()};be=ep+1
    print(sp,ep+1,round(f,4),round(time.time()-t0),flush=True)
net.load_state_dict(keep);g=lambda ii:pred(ii).reshape(len(ii),4,16).mean(1)
np.savez(out,va=va,pva=g(va),te=te,pte=g(te),epoch=be);torch.save(dict(model=keep,epoch=be,split=sp,seed=seed),out[:-3]+'pt')
