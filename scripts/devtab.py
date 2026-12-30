import numpy as np,glob,sys,pandas as pd;from sklearn.metrics import balanced_accuracy_score as BA
y=np.load('./data/k.npy')[:,1];R=[]
def score(t,P):
    w=t%3!=0;p=.5*(P[:,4]+1-P[:,[7,10,13]].sum(1))>.5;g=lambda q:BA(w[q],p[q]) if q.any() and len(set(w[q]))>1 else np.nan;c=t%3
    e=w;l3=BA(c[e],P[e][:,5:7].argmax(1)+1)
    q=t<2;return dict(L2=g(t>=0),L2sq=g(t<3),L2ext=g((t>2)&(t<6)),sqE1=g(q),L3=l3,flat9=BA(t,P[:,7:].argmax(1)))
if __name__=='__main__':
    for f in glob.glob('./runs/*.npz'):
        z=np.load(f);sp,c,sd=f.split('/')[-1][:-4].split('__');R.append(dict(prot='trial' if sp[:2]=='sd' else 'subj',cfg=c,split=sp,seed=sd,**score(y[z['va']],z['pva'])))
    R=pd.DataFrame(R);g=R.groupby(['prot','cfg']);o=(g[['L2','L2sq','L2ext','sqE1','L3','flat9']].mean()*100).round(2);o['sdL2']=(g.L2.std()*100).round(1);o['n']=g.size();print(o.to_string())
