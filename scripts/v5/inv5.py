"""Numerical check that the network with separate encoders (E3), and SymDual-Net without the forefoot unit (E4), give the same output for both leg orders. Random inputs, trained weights."""
import sys,glob;sys.path.insert(0,'scripts');sys.path.insert(0,'.');import torch,numpy as np;from sym5 import Net
R='runs5/';w=0;n=0
for f in sorted(glob.glob(R+'*sepinv__s*.pt')+glob.glob(R+'gx_*__sym+noctx+dual+notoe__s*.pt')):
    q=torch.load(f,weights_only=False);C=q['cfg'];sd=q['model'];gx='gx_' in f;S=q['mu'].shape[-3] if q['mu'].ndim>3 else q['mu'].shape[1];tk=(3 if C['toe'] else 2) if gx else 0
    m=Net(S=S,emg=bool(C['emg']),tilt=bool(C['tilt']),outs=q['outs'],inv=C['inv'],ctx=C['ctx'],shared=C['shared'],odd=C['odd'],alg=C['alg'],dist=C['dist'],dual=C['dual'],trunk=tk);m.load_state_dict(sd);m.eval()
    if C.get('sepinv'):m.sep=1;m.S.sep=1
    g=torch.Generator().manual_seed(1);x=torch.randn(16,2,S,q['mu'].shape[-2],256,generator=g);d=torch.randn(16,generator=g);t=tf=None
    if tk:t=torch.randn(16,tk,6,256,generator=g);tf=torch.randn(16,tk,6,256,generator=g)
    with torch.no_grad():
        o=lambda x,t,tf:torch.cat([torch.cat(m.cold(m.embed(x,d,t,tf)),1),torch.cat(m.S(x,t,tf),1)],1);w=max(w,float((o(x,t,tf)-o(x.flip(1),tf,t)).abs().max()));n+=1
print('networks',n,'largest absolute change of any logit',w)
