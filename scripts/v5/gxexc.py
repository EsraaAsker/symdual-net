"""Exchanged-order predictions of the version 4 GAITEX networks (stored weights, no training) -> runs5/exc_gx_*.npz"""
import sys;sp=sys.argv[1];sys.argv=['x','gx',sp,'te'];src=open('scripts/explain5.py').read();exec(src[:src.index('O=[];E=[];u=ds==')])
for c in('sym+noctx+dual','fcn','unitcnn','cnnbilstm','gru','tf'):
    for sd in(1,2,3):
        n,nm,ii,x,d,u,z=prep(c,sd);r=run(n,nm,x,d,u)['full'];ref=z['pte'] if nm!='sym' else (z['pte']+z['pst'])/2;assert np.abs(r-ref).max()<1e-3
        np.savez(f'runs5/exc_gx_{sp}__{c}__s{sd}.npz',te=ii,p=run(n,nm,x.flip(1) if nm!='sym' else torch.tensor((X0[ii][:,::-1].copy()-torch.load(R2+f"gx_{sp}__{c}__s{sd}.pt",weights_only=False)["mu"].numpy())/torch.load(R2+f"gx_{sp}__{c}__s{sd}.pt",weights_only=False)["sd"].numpy()).float(),d,(u[1],u[0]))['full'])
print(sp)
