"""Round 5 copy of explain2.py: seeds 1-3, one row per seed, KneE-PAD/PHYTMO/GAITEX -> out5/ex"""
"""usage: explain2.py DATASET SPLIT [va|te]. Inference only, trained seed-1 networks: (a) occlusion of input groups in SymDual-Net, per path;
(b) share of correct/incorrect decisions that change, and balanced accuracy, when the two legs are exchanged at the input. -> out2/ex/*.csv"""
import sys,os,json;sys.path.insert(0,'./scripts');import numpy as np,torch,pandas as pd;from sym import Net;from pub import PUB;from final4 import met,wrong,FULL
torch.set_num_threads(1);ds,sp=sys.argv[1:3];part=sys.argv[3] if len(sys.argv)>3 else 'te';R2='./runs2/';D='./data/'
UU=None
if ds=='kp':
    from feats import F;k=np.load(D+'k.npy');s,y,L=k[:,0],k[:,1],k[:,3]/148.148;X0=np.load(D+'trial256.npy').copy();FL=np.append(F,[1.]*(X0.shape[3]-6)).astype('f4')[:,None];X0[:,1]*=FL
else:
    z=np.load(D+ds+'.npz');X0,K=z['X'].copy(),z['K'];s,L=K[:,0],K[:,3]/100.;FL=np.array([1,-1,1,-1,1,-1.] if ds=='ph' else [1,1,-1,-1,-1,1.],'f4')[:,None];X0[:,1]*=FL
    if ds=='gx':UU=z['U'].copy()
def prep(c,sd):
    q=torch.load(R2+f'{ds}_{sp}__{c}__s{sd}.pt',weights_only=False);z=np.load(R2+f'{ds}_{sp}__{c}__s{sd}.npz');ii=z['te'] if part=='te' else z['va'];u=None
    test=set(z['te'].tolist())|set(z['va'].tolist());tr=np.array([i for i in range(len(X0)) if i not in test]);x=torch.tensor((X0[ii]-q['mu'].numpy())/q['sd'].numpy()).float();d=torch.tensor(np.log(L/L[tr].mean())[ii],dtype=torch.float32)
    if UU is not None:mu=UU[tr].mean((0,3))[None,:,:,None];sd=UU[tr].std((0,3))[None,:,:,None]+1e-6;u=(torch.tensor((UU[ii]-mu)/sd).float(),torch.tensor((UU[ii]*FL-mu)/sd).float())
    if q['name']=='sym':C=q['cfg'];n=Net(S=x.shape[2],emg=bool(C['emg']),tilt=bool(C['tilt']),outs=q['outs'],inv=C['inv'],ctx=C['ctx'],shared=C['shared'],odd=C['odd'],alg=C['alg'],dist=C['dist'],dual=C['dual'],trunk=3 if u else 0)
    else:n=PUB[q['name']](x.shape[2]*2*x.shape[3]+(18 if u else 0),2*x.shape[2]+(3 if u else 0),q['outs'])
    n.load_state_dict(q['model']);n.eval();return n,q['name'],ii,x,d,u,z
def run(n,nm,x,d,u):
    sm=lambda o:torch.cat([v.softmax(1) for v in o],1).numpy()
    with torch.no_grad():
        if nm=='sym':
            a,b=u or (None,None);t=np.concatenate([sm(n.cold(n.embed(x[i:i+128],d[i:i+128],None if a is None else a[i:i+128],None if b is None else b[i:i+128]))) for i in range(0,len(x),128)]);v=np.concatenate([sm(n.S(x[i:i+128],None if a is None else a[i:i+128],None if b is None else b[i:i+128])) for i in range(0,len(x),128)]);return {'full':(t+v)/2,'temporal':t,'distribution':v}
        w=x.flatten(1,3)
        if u:w=torch.cat([w,u[0].flatten(1,2)],1)
        return {'full':np.concatenate([sm(n(w[i:i+128])) for i in range(0,len(w),128)])}
O=[];E=[];u=ds=='gx'
G={'none':lambda x,u:(x,u)}
def occ(sel,ut=None):
    def f(x,u):
        x=x.clone();x[sel]=0
        if u:u=(u[0].clone(),u[1].clone());[v.__setitem__(ut,0) for v in u if ut is not None]
        return x,u
    return f
A=slice(None);G['acceleration or gravity']=occ((A,A,A,slice(0,3)),(A,A,slice(0,3)));G['angular rate']=occ((A,A,A,slice(3,6)),(A,A,slice(3,6)))
if ds=='kp':G['sEMG']=occ((A,A,A,slice(6,None)))
for j,m in enumerate(dict(kp=['rectus femoris unit','hamstrings unit','tibialis anterior unit','gastrocnemius unit'],ph=['unit 1','unit 2'],gx=['foot','lower leg','upper leg'])[ds]):G[m]=occ((A,A,j))
if u:G['pelvis, sternum, toe units']=occ((slice(0,0),),A)
for sd in(1,2,3):
    n,nm,ii,x,d,u,z=prep(FULL,sd);r=run(n,nm,x,d,u);ref=z['pte' if part=='te' else 'pva'];assert np.abs(r['temporal']-ref).max()<1e-3,np.abs(r['temporal']-ref).max()
    for g,f in G.items():
        a,b=f(x,u)
        for p,P in run(n,nm,a,d,b).items():O.append(dict(ds=ds,seed=sd,split=sp,occluded=g,path=p,**met(ds,ii,P)))
sw=lambda x,u:(x.flip(1),(u[1],u[0]) if u else None)
for sd in(1,2,3):
    for c in (FULL,FULL+'+noinv+noflip','fcn','unitcnn','cnnbilstm','gru','tf','fcn+mirror','unitcnn+mirror','cnnbilstm+mirror','gru+mirror','tf+mirror'):
        if not os.path.exists(R2+f'{ds}_{sp}__{c}__s{sd}.pt'):print('missing',c,sd);continue
        n,nm,ii,x,d,u,z=prep(c,sd);a=run(n,nm,x,d,u)['full'];b=run(n,nm,*[sw(x,u)[0],d,sw(x,u)[1]])['full'];m0,m1=met(ds,ii,a),met(ds,ii,b);E.append(dict(ds=ds,seed=sd,split=sp,arm=c,changed=100*((wrong(ds,ii,a)>.5)!=(wrong(ds,ii,b)>.5)).mean(),maxdiff=np.abs(a-b).max(),BA=m0['BA_all'],BA_swapped=m1['BA_all']))
os.makedirs('./out5/ex',exist_ok=True);t='' if part=='te' else 'va_';pd.DataFrame(O).to_csv(f'./out5/ex/{t}occ_{ds}_{sp}.csv',index=False);pd.DataFrame(E).to_csv(f'./out5/ex/{t}swap_{ds}_{sp}.csv',index=False)
if part=='va':print(pd.DataFrame(O)[['occluded','path','BA_all','BA_e0','BA_e1']].round(1).to_string());print(pd.DataFrame(E).round(4).to_string())
