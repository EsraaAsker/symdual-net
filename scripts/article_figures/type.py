"""Fig. 10: change in error-type balanced accuracy when an input group is removed (out4/xai_type.csv)"""
import sys;sys.path.insert(0,'scripts');import pandas as pd,numpy as np,fig_schem as fs;from fig_schem import plt,T,S
fs.OUT='figures/';D=pd.read_csv('./out4/xai_type.csv');D=D[D.occluded!='none'];BL,GR='#257de0','#b9b9b9'
f,x=plt.subplots(1,4,figsize=(7.4,3.1),gridspec_kw=dict(wspace=.08))
lab={'acceleration or gravity':'Acceleration / gravity','angular rate':'Angular rate','pelvis, sternum, toe units':'Trunk, toes','quarter 1':'Time 0–25%','quarter 2':'Time 25–50%','quarter 3':'Time 50–75%','quarter 4':'Time 75–100%'}
f.clf();gs=f.add_gridspec(1,5,width_ratios=[1,1,.62,1,1],wspace=.1)
P=[(0,'kp',0,'a   KneE-PAD squat'),(1,'kp',1,'b   KneE-PAD extension'),(3,'gx',0,'c   GAITEX RD'),(4,'gx',1,'d   GAITEX RGS')]
for c,d,e,t in P:
    a=f.add_subplot(gs[c]);q=D[(D.ds==d)&(D.ex==e)].reset_index(drop=True)
    for i,r in q.iterrows():
        sig=r.hi<0;a.barh(i,r.change,height=.58,color=BL if sig else GR,zorder=2);a.plot([r.lo,r.hi],[i,i],color=T,lw=.9,zorder=3)
    a.axvline(0,color='#9a9a9a',lw=.8);a.set_xlim(-50,10);a.set_ylim(len(q)-.4,-.6);a.set_title(t,loc='left',fontsize=7.8,weight='bold',color=T);a.set_xticks([-40,-20,0]);a.tick_params(length=0,colors=S,labelsize=7)
    for s in('top','right','left'):a.spines[s].set_visible(False)
    a.spines['bottom'].set_color('#bdbdbd');a.grid(axis='x',color='#e8e8e8',lw=.7);a.set_axisbelow(True)
    n=[lab.get(v,v[0].upper()+v[1:].replace(' unit','') if v!='sEMG' else v) for v in q.occluded];a.set_yticks(range(len(q)),n if c in(0,3) else ['']*len(q),fontsize=7)
f.text(.5,-.03,'Change in balanced accuracy for the type of error (points)',ha='center',fontsize=7.5,color=S)
h=[plt.Rectangle((0,0),1,1,color=BL),plt.Rectangle((0,0),1,1,color=GR),plt.Line2D([],[],color=T,lw=.9)];f.legend(h,['Interval below zero','Interval includes zero','95% interval'],ncol=3,frameon=False,fontsize=7,loc='lower center',bbox_to_anchor=(.5,-.13));fs.save(f,'fig10_errortype')
