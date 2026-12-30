from ev import *;import pandas as pd
O=[]
for d in('kp','ph','gx'):
    t=T(d,[tree(d,s) for s in(1,2,3)]);y=T(d,[net(d,SYM,s,root=W+'runs2/') for s in(1,2,3)]);ta,ya=T(d,[avg([tree(d,s) for s in(1,2,3)])]),T(d,[avg([net(d,SYM,s,root=W+'runs2/') for s in(1,2,3)])])
    for n,a,b in(('single',y,t),('averaged',ya,ta)):
        r=diff(a,b);O.append(dict(ds=d,kind=n,**{'sym_'+x:v for x,v in one(a).items()},**{'tree_'+x:v for x,v in one(b).items()},**r,needed=need(r,r['n'])))
    for ex in range(NE[d]):
        a,b=[T(d,[f(s) for s in(1,2,3)],ex=ex) for f in(lambda s:net(d,SYM,s,root=W+'runs2/'),lambda s:tree(d,s))];O.append(dict(ds=d,kind=f'single, exercise {ex}',**{'sym_'+x:v for x,v in one(a).items()},**{'tree_'+x:v for x,v in one(b).items()},**diff(a,b)))
    if d=='kp':
        for sp in F[d]:z=np.load(R5+f'trees_kp_{sp}__s1.npz');q=np.load(W+f'runs/feat_et_{sp}_test.npy');print(sp,'stored V4 trees vs refit, correlation',np.corrcoef(sc('kp',q),1-z['p'][:,z['cls']%3==0].sum(1))[0,1].round(3))
O=pd.DataFrame(O);O.to_csv('results_v5/e1_trees.csv',index=False);pd.set_option('display.width',250);pd.set_option('display.max_columns',40);print(O.round(3).T.to_string())
