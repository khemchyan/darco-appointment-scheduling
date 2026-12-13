from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
P=Path(__file__).parent; F=P/'figures'; F.mkdir(exist_ok=True)
D=P/'data'
x=pd.read_csv(D/'confirm.csv'); y=x[x['mode']=='on']; z=pd.read_csv(D/'scale_check.csv'); o=pd.read_csv(D/'online.csv')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.dpi':300,'font.family':'DejaVu Sans'})
def save(fig,i):
 fig.tight_layout();fig.savefig(F/f'Fig{i}.png',bbox_inches='tight');fig.savefig(F/f'Fig{i}.pdf',bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(6.5,2.5)); ax.set_xlim(0,12);ax.set_ylim(-.2,3);ax.set_xticks(range(13));ax.set_xlabel('Time slot');ax.set_yticks([.5,1.5,2.5],['Edge booking','Interior booking','Original gap']);
for yy,book in [(2.5,None),(1.5,5),(.5,0)]:
 ax.add_patch(Rectangle((0,yy-.28),12,.56,color='#c9dce9',ec='black' if False else None));
 if book is not None: ax.add_patch(Rectangle((book,yy-.28),3,.56,color='#45546a'));ax.text(book+1.5,yy,'New',color='white',ha='center',va='center')
ax.text(6,2.5,'12 free slots',ha='center',va='center');ax.text(10,.5,'9 free',ha='center',va='center');ax.text(2.5,1.5,'5 free',ha='center',va='center');ax.text(10,1.5,'4 free',ha='center',va='center');save(fig,1)
fig,ax=plt.subplots(figsize=(6.5,2.6)); ax.axis('off'); stages=['Calendar, request\n& scenarios','Gap signatures\n& grouping','Dual DP &\nplan prefixes','Bounds & MILP\nrefinement','Action & regret\ncertificate'];
for i,s in enumerate(stages):
 x0=.01+i*.198;ax.add_patch(Rectangle((x0,.38),.18,.30,transform=ax.transAxes,facecolor='#e5edf4',edgecolor='#334b65'));ax.text(x0+.09,.53,s,ha='center',va='center',transform=ax.transAxes,fontsize=7.8)
 if i<4:ax.annotate('',xy=(x0+.198,.53),xytext=(x0+.18,.53),xycoords=ax.transAxes,arrowprops={'arrowstyle':'->','lw':1})
ax.text(.5,.18,'Reusable structural calculations are separated from candidate-specific refinement.',ha='center',transform=ax.transAxes,fontsize=9);save(fig,2)
fig,ax=plt.subplots(figsize=(6,3.2));g=y.groupby(['wide','repeated'])[['actions','groups']].sum();labels=['Narrow / diverse','Narrow / repeated','Wide / diverse','Wide / repeated'];i=np.arange(4);ax.bar(i-.18,g.actions,.36,label='Actions');ax.bar(i+.18,g.groups,.36,label='Classes',hatch='//');ax.set_xticks(i,labels,rotation=15,ha='right');ax.set_ylabel('Total candidates');ax.legend(frameon=False);save(fig,3)
fig,ax=plt.subplots(figsize=(6,3.2));m=x.groupby('mode').agg(cert=('certified','mean'),optimal=('regret',lambda v:(v==0).mean())).loc[['off','adaptive','on']];i=np.arange(3);ax.bar(i-.18,100*m.cert,.36,label='Certified');ax.bar(i+.18,100*m.optimal,.36,label='Actually optimal',hatch='//');ax.set_xticks(i,['Off','Adaptive','On']);ax.set_ylim(0,105);ax.set_ylabel('Instances (%)');ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.18),ncol=2);save(fig,4)
fig,ax=plt.subplots(figsize=(6.3,3.4));cols=['raw_ms','group_ms','joint_ms','grouped_joint_ms','ms'];ax.boxplot([y[c].clip(lower=.001) for c in cols],tick_labels=['Enumerated','Grouped\nenumeration','Joint','Grouped\njoint','DARCO'],showfliers=True);ax.set_yscale('log');ax.set_ylabel('Runtime (ms, log scale)');save(fig,5)
fig,ax=plt.subplots(figsize=(6.3,3.4));g=z[z['mode']=='True'].groupby(['n','repeat'])[['actions','groups']].sum();
for r,lab,mk in [(False,'Diverse','o'),(True,'Repeated','s')]:
 a=g.xs(r,level='repeat');ax.plot(a.index,100*(1-a.groups/a.actions),marker=mk,label=lab)
ax.set_ylim(0,105);ax.set_xticks([10,40,100]);ax.set_xlabel('Employees');ax.set_ylabel('Candidate reduction (%)');ax.legend(frameon=False);save(fig,6)
fig,ax=plt.subplots(figsize=(6.4,3.7));g=z.groupby(['n','repeat','mode']).ms.median();i=np.arange(6);labs=['10 D','10 R','40 D','40 R','100 D','100 R'];
for j,(mode,label) in enumerate([('False','Off'),('True','On'),('auto','Adaptive')]): ax.bar(i+(j-1)*.25,[g.loc[n,r,mode] for n in [10,40,100] for r in [False,True]],.24,label=label)
ax.set_yscale('log');ax.set_xticks(i,labs);ax.set_ylabel('Median time (ms, log scale)');ax.legend(frameon=False);save(fig,7)
fig,ax=plt.subplots(figsize=(6.3,3.6));g=o.groupby(['policy','miss'])[['requests','accepted']].sum();pols=['earliest','best_fit','closest','window_gap','greedy_scenario','darco','hybrid'];i=np.arange(len(pols));
for j,(miss,lab) in enumerate([(False,'Matched'),(True,'Biased')]):
 a=g.xs(miss,level='miss').loc[pols];ax.barh(i+(j-.5)*.34,100*a.accepted/a.requests,.34,label=lab)
ax.set_yticks(i,['Earliest','Best fit','Closest','Weighted gap','Scenario greedy','DARCO','Hybrid']);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Acceptance (%)');ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.15),ncol=2);save(fig,8)
fig,ax=plt.subplots(figsize=(6.2,2.6)); vals=[.136612,.273224];lo=[-.6935295,-.8584307];hi=[.9408919,1.4888758];ax.errorbar(vals,[1,0],xerr=[np.array(vals)-lo,np.array(hi)-vals],fmt='o',capsize=5,color='#294e75');ax.axvline(0,linestyle='--',color='gray');ax.set_yticks([1,0],['Matched forecast','Biased forecast']);ax.set_xlabel('DARCO minus weighted gap (percentage points)');save(fig,9)
