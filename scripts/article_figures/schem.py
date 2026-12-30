"""Schematic figures for the three-dataset paper."""
import sys;sys.path.insert(0,'scripts');import fig_schem as fs;from fig_schem import *;import numpy as np,json;fs.OUT='figures/';save=fs.save;Y='#f2a600'
# 1 preprocessing
f,a=ax(7.2,3.3,14.4,6.6)
R=[('KneE-PAD sEMG',O_,'8 ch, 1259 Hz',[('Band-pass','20–450 Hz'),('Rectify, 10 Hz','log-envelope')]),('KneE-PAD IMU',B,'48 ch, 148 Hz',[('Low-pass','20 Hz'),('Reflect right leg','mediolateral axis x')]),('PHYTMO IMU',B,'24 ch, 100 Hz',[('Relative clock','low-pass, segment'),('Reflect right leg','mediolateral axis y')]),('GAITEX orientation',A,'9 segments, 100 Hz',[('Gravity and rate','low-pass 10 Hz'),('Reflect right leg','mediolateral axis z')])]
for i,(n,c,s,st) in enumerate(R):
    y=5.25-i*1.6;box(a,0,y,2.7,1.15,n,c,s);x=2.7
    for t,u in st:box(a,x+.5,y,2.5,1.15,t,c,u);ar(a,(x,y+.57),(x+.5,y+.57));x+=3
    ar(a,(x,y+.57),(9.5,3.65+(.35-.23*i)))
box(a,9.5,2.75,2.1,1.6,'Resample',G,'256 points');box(a,12.2,2.75,2.2,1.6,'Standardise',G,'training set only');ar(a,(11.6,3.55),(12.2,3.55));save(f,'fig1_preprocessing')
# 2 architecture
f,a=ax(7.2,4.5,14.4,9)
box(a,0,6.3,2,1.1,'Left leg $x_L$',B,'S units × C ch.');box(a,0,3.9,2,1.1,r'Right leg $\tilde{x}_R$',O_,'reflected')
a.annotate('',(1,6.25),(1,5.05),arrowprops=dict(arrowstyle='<|-|>',lw=1,color=A));a.text(.9,5.65,r'exchange $\pi$',color=S,fontsize=7,va='center',ha='right')
a.text(3.1,8.55,'Temporal path',color=S,fontsize=8,style='italic');a.text(3.1,1.15,'Distribution path',color=S,fontsize=8,style='italic')
for y in(7.05,5.55):box(a,3.1,y,2.5,1.05,r'Limb encoder $f_\theta$',B,'motion, sEMG, posture',fs=7)
a.plot([4.35,4.35],[6.63,7.02],color=S,lw=1,ls=':');a.text(4.45,6.82,'shared weights',color=S,fontsize=6.3,va='center')
for y in(3.2,1.7):box(a,3.1,y,2.5,1.05,r'Statistics + $\rho$',O_,'15 per channel',fs=7)
a.plot([4.35,4.35],[2.78,3.17],color=S,lw=1,ls=':');a.text(4.45,2.97,'shared weights',color=S,fontsize=6.3,va='center')
ar(a,(2,7.0),(3.1,7.55));ar(a,(2,4.7),(3.1,6.0));ar(a,(2,6.6),(3.1,3.9));ar(a,(2,4.2),(3.1,2.3))
for y,c,s in((6.2,B,r'$[h_1;h_2;h_1-h_2]$'),(2.35,O_,r'$[r_1;r_2;r_1-r_2]$')):
    box(a,6.35,y,2.2,1.25,'Leg fusion',c,s,fs=7);d=.62;ar(a,(5.6,y+1.35),(6.35,y+.85));ar(a,(5.6,y-.1),(6.35,y+.4))
box(a,9.2,6.2,2.05,1.25,'Task attention',B,'one per task');ar(a,(8.55,6.82),(9.2,6.82));box(a,9.2,2.35,2.05,1.25,'Dense layer',O_,'64 units');ar(a,(8.55,2.97),(9.2,2.97))
for y,c,t in((6.2,A,'temporal heads'),(2.35,A,'distribution heads')):box(a,11.9,y,2.5,1.25,r'Mean over $\{1,\pi\}$',A,t);ar(a,(11.25,y+.62),(11.9,y+.62))
box(a,11.9,4.15,2.5,1.25,'Average',G,'four task outputs');ar(a,(13.15,6.2),(13.15,5.4));ar(a,(13.15,3.6),(13.15,4.15));a.text(12.98,5.8,'loss 1',ha='right',color=S,fontsize=6.5,va='center');a.text(12.98,3.87,'loss 2',ha='right',color=S,fontsize=6.5,va='center')
save(f,'fig2_architecture')
# 3 protocols
C={'train':B,'val':Y,'test':O_};f,x=plt.subplots(1,3,figsize=(7.2,2.5),gridspec_kw=dict(wspace=.42,width_ratios=[1,1.1,.95]));D='./data/'
for q,a in enumerate(x):
    n=[5,4,2][q]
    for i in range(n):
        if q==2:v=[(24,'train'),(6,'test')] if i==0 else [(15,'train'),(4,'test')]
        else:
            S_=json.load(open(D+(f'subject_independent_fold{i}.json' if q==0 else f'sd{42+i}.json')));v=[(len({z.split('/')[0] for z in S_[k_]}) if q==0 else len(S_[k_]),c) for k_,c in(('train','train'),('inner_val','val'),('test','test'))]
        l=0
        for w,c in v:a.barh(i,w,left=l,color=C[c],height=.62 if q<2 else .4,edgecolor='white',lw=1.2);a.text(l+w/2,i,str(w) if q<2 or c=='train' or i==0 else '3–4',ha='center',va='center',color='white' if c=='train' else T,fontsize=6.8);l+=w
    a.set_yticks(range(n),[[f'Fold {i}' for i in range(5)],[f'Seed {42+i}' for i in range(4)],['PHYTMO','GAITEX']][q]);a.invert_yaxis();a.set_xlabel(['Patients','Trials','Participants per fold'][q]);a.set_title(['a   KneE-PAD, unseen','b   KneE-PAD, known','c   PHYTMO, GAITEX, unseen'][q],loc='left',fontsize=8.2,weight='bold')
    for s in('top','right','left'):a.spines[s].set_visible(False)
    a.tick_params(length=0)
f.legend([plt.Rectangle((0,0),1,1,fc=C[c]) for c in C],['Training','Inner validation','Test'],ncol=3,loc='lower center',frameon=False,bbox_to_anchor=(.5,-.17));save(f,'fig3_protocols')
