"""Results in the settings of published studies: GAITEX LOSO four-class macro-F1 and accuracy per exercise (per person and pooled), and best binary balanced accuracy."""
from final4 import *;from sklearn.metrics import f1_score
def rep(tag,sps,arm=FULL,ss=(1,)):
    s,e,c,m,ne=LAB['gx'];A=[]
    for sp in sps:
        try:A.append(seeds(lambda q:load('gx',sp,arm,q),ss))
        except FileNotFoundError:pass
    i,P=pooled(A);print(tag,len(A),len(i))
    for k,n in enumerate(('RD','RGS')):
        j=e[i]==k;q=P[j][:,-8:][:,4*k:4*k+4].argmax(1);t=c[i][j];u=s[i][j];pp=[f1(t[u==a],q[u==a],range(4)) for a in np.unique(u)];w=t>0;b=(wrong('gx',i,P)[j]>.5);print(n,'pooled macroF1 %.1f acc %.1f | per person F1 mean %.1f sd %.1f | binary BA %.1f'%(f1(t,q,range(4)),100*(t==q).mean(),np.mean(pp),np.std(pp,ddof=1),50*(b[w].mean()+(~b[~w]).mean())))
rep('LOSO',[f'l{i}' for i in range(19)]);rep('repetition holdout',[f'r{i}' for i in range(5)]);rep('5 folds, 1 seed',G);
