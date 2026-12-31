"""E9. The temporal path of SymDual-Net alone (one network, no averaging of two paths) against the strengthened comparison networks. Stored predictions only."""
import sys;sys.path.insert(0,'scripts/v5')
from ev import *;import pandas as pd;pd.set_option('display.width',250);pd.set_option('display.max_columns',40)
SD=(1,2,3);R=W+'runs2/';B=pd.read_csv('results_v5/e2_chosen.csv')
def tp(s):
    L=[]
    for sp in F['kp']:z=np.load(R+f'kp_{sp}__{SYM}__s{s}.npz');L.append((z['te'],sc('kp',z['pte'])))
    return srt(L)
O=[]
for kind in('single','averaged'):
    g=(lambda A:[avg(A)]) if kind=='averaged' else (lambda A:A);y=T('kp',g([tp(s) for s in SD]));f=T('kp',g([net('kp',SYM,s,root=R) for s in SD]));L=[dict(kind=kind,arm='temporal path',**one(y)),dict(kind=kind,arm='full model',**one(f),**diff(f,y))]
    for _,b in B.iterrows():a=T('kp',g([net('kp',b.cfg,s,mode='avg') for s in SD]));L.append(dict(kind=kind,arm=b.net,**one(a),**diff(y,a)))
    P=pd.DataFrame(L);i=P.index[2:];P.loc[i,'p_boot_holm']=holm(P.p_boot[2:]);P.loc[i,'p_wilcoxon_holm']=holm(P.p_wilcoxon[2:]);O.append(P)
O=pd.concat(O);O.to_csv('results_v6/e9_temporal_path.csv',index=False);print(O.drop(columns=['acc','sd_boot','n']).round(3).to_string())
