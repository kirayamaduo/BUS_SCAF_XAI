"""Generate English 320-dpi figures from Fold-1 results. Run after analyse.py and faith.py."""
from pathlib import Path
import json
if __name__=='__main__':
    import fold1
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


OUT=Path(__file__).resolve().parent
NAVY='#102D51'
MUTED='#465E72'
BLUE='#1169AD'
ORANGE='#C45313'
TEAL='#08796E'
GREY='#68778A'
GRID='#DAE4EE'
COLORS=[BLUE,ORANGE]
NAMES=['E3','E6']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':GRID,'axes.labelcolor':MUTED,
 'axes.titlecolor':NAVY,'text.color':NAVY,'xtick.color':MUTED,'ytick.color':MUTED,
 'axes.titleweight':'bold','axes.titlesize':13,'xtick.major.size':0,'ytick.major.size':0,
 'axes.axisbelow':True,'savefig.facecolor':'white'})
q=pd.read_csv(OUT/'localisation.csv')
a,b=[q[q.model==m].set_index('ID') for m in NAMES]
s=json.loads((OUT/'summary.json').read_text())
def page(title,subtitle,wh=(13,6.4)):
    fig=plt.figure(figsize=wh)
    fig.text(.045,.93,title,weight='bold',fontsize=21,va='center')
    fig.text(.046,.86,subtitle,fontsize=12,color=MUTED,va='center')
    return fig
def finish(fig,name,note):
    fig.text(.045,.064,note,color=MUTED,fontsize=10)
    fig.text(.045,.023,'BUS-BRA   /   Scratch checkpoints   /   Exploratory Fold 1 validation used for checkpoint selection',fontsize=9,color=GREY)
    fig.savefig(OUT/(name+'.png'),dpi=320)
    plt.close(fig)
def key(fig,names,colors,y=.79,x=.045,markers=None):
    markers=markers or ['s']*len(names)
    handles=[Line2D([],[],marker=m,ls='',ms=9,color=c,label=n) for n,c,m in zip(names,colors,markers)]
    fig.legend(handles=handles,bbox_to_anchor=(x,y),loc='center left',frameon=False,ncol=len(names),borderaxespad=0,handletextpad=.3)

def sampling():
    old=a[a.original20]
    fig=page('Sampling bias in the initial XAI evaluation',
      'The first ten scans per class came from one scanner and one BI-RADS category. The full fold contains all four of each.')
    key(fig,[f'Initial sample   ·   {len(old)} scans, {old.Case.nunique()} patients',
             f'Full fold   ·   {len(a)} scans, {a.Case.nunique()} patients'],[TEAL,BLUE])
    for x,w,title,field,labels in [(.16,.215,'Scanner','Device',['GE Logiq 7','GE Logiq 5','Toshiba Aplio 300','U-Systems']),
        (.445,.19,'BI-RADS','BIRADS',['2','3','4','5']),(.765,.17,'Scans per patient','Case',['1 scan','2 scans'])]:
        ax=fig.add_axes([x,.225,w,.44])
        for j,(g,col) in enumerate(zip([old,a],[TEAL,BLUE])):
            if field=='Case':
                z=g.groupby('Case').size().astype(str).map({'1':'1 scan','2':'2 scans'})
            else:
                z=g[field].astype(str).str.split(' @').str[0]
            counts=z.value_counts().reindex(labels,fill_value=0)
            ys=np.arange(len(labels))+(j-.5)*.34
            ax.barh(ys,counts/len(z),height=.27,color=col)
            for y,n in zip(ys,counts):
                ax.text(n/len(z)+.025,y,str(n),color=col,va='center',fontsize=11,weight='bold')
        ax.set_yticks(range(len(labels)),labels)
        ax.set_ylim(len(labels)-.5,-.5)
        ax.set_xticks([0,.5,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
        ax.set_xlim(0,1.21)
        ax.grid(axis='x',color=GRID)
        ax.set_title(title,loc='left',pad=14)
        ax.set_xlabel('Share of '+('patients' if field=='Case' else 'scans'),labelpad=9)
    finish(fig,'01_sampling','Bar labels give counts. The initial sample is included in the full fold. Mean lesion coverage at 256 × 256 rose from '
           +f'{old.lesion_area_frac.mean():.2%} to {a.lesion_area_frac.mean():.2%}.')

def benchmark():
    fig=page('Full Fold 1 explainability benchmark',
        f'{len(a)} paired scans from {a.Case.nunique()} patients. E6 has lower classification localisation, while segmentation CAM-IoU is similar.')
    key(fig,['E3   standard skips + global pooling','E6   SCAF + mask pooling','Uniform map'],[BLUE,ORANGE,GREY],markers=['o','D','|'])
    ax=fig.add_axes([.205,.19,.42,.465])
    ax.set_xlim(0,1)
    ax.set_ylim(3.5,-.5)
    ax.set_yticks(range(4),['Classification EPG','Classification CAM-IoU','Segmentation EPG','Segmentation CAM-IoU'])
    ax.grid(axis='x',color=GRID)
    ax.set_xlabel('Mean score across scans',labelpad=7)
    u=a.lesion_area_frac.mean()
    ax.axvline(u,ls='--',color=GREY,lw=1.6)
    ax.text(u,-.63,f'{u:.4f}',color=GREY,ha='center',fontsize=10)
    for x,title,col in [(1.12,'E3',BLUE),(1.31,'E6',ORANGE),(1.63,'E6 − E3   [95% CI]',NAVY)]:
        ax.text(x,-.65,title,ha='center',color=col,weight='bold',clip_on=False)
    for i,k in enumerate(['epg_cls','cam_iou_cls','epg_seg','cam_iou_seg']):
        v=[a[k].mean(),b[k].mean()]
        ax.plot(v,[i-.10,i+.10],color='#9EB0C2',lw=2)
        for j,(x,col,m) in enumerate(zip(v,COLORS,'oD')):
            ax.scatter(x,i+(j-.5)*.20,s=90,marker=m,color=col,zorder=3)
            ax.text(1.12+.19*j,i,f'{x:.4f}',ha='center',va='center',color=col,weight='bold')
        ci=s['paired'][k]
        ax.text(1.63,i,"{delta:+.3f}  [{lo:+.3f}, {hi:+.3f}]".format(**ci),fontsize=10.5,ha='center',va='center')
    finish(fig,'02_localisation','Paired patient bootstrap, 10,000 draws. Uniform EPG and CAM-IoU equal the lesion fraction. CAM threshold = 50% of each peak.')

def stratified():
    frame=pd.read_csv(OUT/'strata.csv')
    fig=page('Localisation by scanner, class and lesion size',
       'Dots show image means. Vertical marks indicate uniform scores. Matched predictions use scans where both models agreed.',(14,9.5))
    key(fig,['E3','E6','Uniform'],[BLUE,ORANGE,GREY],y=.802,markers=['o','D','|'])
    groups=['Device','true_class','paired_targets','area_bin']
    frame=frame[(frame.group!='paired_targets')|frame.level.isin(['0/0','1/1'])]
    frames=[frame[(frame.group.isin(groups))&(frame.model==m)].copy() for m in NAMES]
    for z in frames:
        z['rank']=z.group.map(dict(zip(groups,range(3))))
        z.sort_values('rank',kind='stable',inplace=True)
    z=frames[0]
    labels=[str(t).split(' @')[0].replace('<=','≤') for t in z.level]
    labels[4:8]=['True benign','True malignant','Both predict benign','Both predict malignant']
    ys=np.arange(len(z))+np.array([0]*4+[.65]*2+[1.3]*2+[1.95]*5)
    for j,(k,title,limit) in enumerate(zip(['epg_cls','cam_iou_cls','epg_seg','cam_iou_seg'],
            ['Classification EPG','Classification IoU','Segmentation EPG','Segmentation IoU'],[.5,.5,1,.8])):
        ax=fig.add_axes([.24+j*.19,.16,.162,.545])
        ax.set_title(title,pad=13,fontsize=12)
        ax.set_ylim(ys[-1]+.55,-.55)
        ax.set_yticks(ys,labels if j==0 else ['']*len(ys))
        if j==0:
            ax.tick_params(axis='y',pad=54,labelsize=10)
            ax.text(-.18,-1.05,'n',transform=ax.get_yaxis_transform(),weight='bold',ha='right')
            for y,n in zip(ys,z.images):
                ax.text(-.18,y,str(n),ha='right',va='center',color=MUTED,transform=ax.get_yaxis_transform())
        ax.set_xlim(0,limit)
        ax.set_xticks(np.linspace(0,limit,5 if limit==.8 else 6))
        ax.grid(axis='x',color=GRID,lw=.8)
        for y in (3.82,6.47,9.12): ax.axhline(y,color=GRID)
        ax.scatter(z.lesion_area_frac,ys,marker='|',s=170,color=GREY,lw=2)
        for r,(data,col,m) in enumerate(zip(frames,COLORS,'oD')):
            ax.scatter(data[k],ys+(r-.5)*.25,color=col,marker=m,s=38,zorder=3)
    finish(fig,'03_strata','IoU refers to thresholded CAMs. Size bins use lesion area at 256 × 256 and include the upper bound. Small groups are descriptive only.')

def qualitative():
    from fold1 import load,explain,CachedBUSDataset,SPLIT,metrics
    # Central example by paired marginal ranks within each category, plus the empty prediction.
    ids=[]
    fields=['epg_cls','cam_iou_cls','epg_seg','cam_iou_seg','dice','lesion_area_frac']
    for label,target in [(0,0),(1,1),(1,0)]:
        keep=(a.true_class==label)&(a.pred_class==target)&(b.pred_class==target)
        z=pd.concat([a.loc[keep,fields],b.loc[keep,fields]],axis=1)
        ids.append((z.rank(pct=True)-.5).abs().mean(axis=1).idxmin())
    ids.append(a.index[a.pred_pixels==0][0])
    tab=pd.read_csv(SPLIT).set_index('ID').loc[ids]
    ds=CachedBUSDataset(tab.image_path.tolist(),tab.mask_path.tolist(),tab.label_bin.tolist())
    models=[load(m) for m in NAMES]
    fig=page('Paired Grad-CAM examples and failure cases',
       'Each row uses the same scan for both models. Mask columns show Dice. Heatmaps show lesion energy (EPG).',(15.2,10.4))
    print('Qualitative cases',ids)
    left=.147
    step=.102
    for j,title in enumerate(['Ultrasound','Reference','Mask','Class CAM','Seg CAM','Mask','Class CAM','Seg CAM']):
        fig.text(left+step*(j+.5),.766,title,ha='center',weight='bold',fontsize=11)
    for j,(col,m) in enumerate(zip(COLORS,NAMES)):
        x=left+step*(2+3*j)
        fig.text(x+step*1.5,.805,m,ha='center',color=col,weight='bold',fontsize=14)
        fig.add_artist(Line2D([x+.005,x+3*step-.005],[.794,.794],transform=fig.transFigure,color=col,lw=2))
    for i,idx in enumerate(ids):
        xx,g,_=ds[i]
        image=ds.imgs[i]
        mask=ds.masks[i]
        y=.603-i*.159
        title=['Typical benign','Typical malignant','Both missed','Empty E3 mask'][i]
        truth='Malignant' if a.at[idx,'true_class'] else 'Benign'
        pred=['M' if t.at[idx,'pred_class'] else 'B' for t in [a,b]]
        fig.text(.02,y+.107,title,weight='bold',fontsize=11)
        fig.text(.02,y+.077,idx,fontsize=10,color=MUTED)
        fig.text(.02,y+.052,'GT  '+truth,fontsize=10,color=MUTED)
        fig.text(.02,y+.027,'E3  '+pred[0]+'    E6  '+pred[1],fontsize=10,color=MUTED)
        def panel(j):
            ax=fig.add_axes([left+step*j+.002,y,.098,.144])
            ax.imshow(image,cmap='gray',vmin=0,vmax=255)
            ax.axis('off')
            return ax
        panel(0)
        panel(1).contour(mask,levels=[.5],colors=['#59FFD1'],linewidths=1.4)
        for j,(model,data) in enumerate(zip(models,[a,b])):
            _,_,pm,cams=explain(model,xx[None].cuda())
            ax=panel(2+3*j)
            if pm.any(): ax.contour(pm,levels=[.5],colors=['#FFE35D'],linewidths=1.3)
            def mark(ax,v):
                ax.text(.025,.03,f'{v:.3f}',transform=ax.transAxes,fontsize=9.5,color='white',
                        bbox=dict(facecolor='#0B192D',alpha=.85,pad=1.6,edgecolor='none'))
            mark(ax,data.at[idx,'dice'])
            for l,task in enumerate(['cls','seg']):
                ax=panel(3+3*j+l)
                cam=cams[task]
                assert abs(metrics(cam,mask)['epg']-data.at[idx,'epg_'+task])<1e-4
                norm=cam/max(float(cam.max()),1e-12)
                ax.imshow(norm,cmap='inferno',alpha=.77*norm**.55,vmin=0,vmax=1)
                mark(ax,data.at[idx,'epg_'+task])
    fig.text(.045,.097,'Green = reference contour     Yellow = prediction     B = benign     M = malignant     Heat intensity is relative to each map’s peak.',fontsize=10,color=MUTED)
    finish(fig,'04_cases','Rows 1–3 are near group medians across both models’ ranks for localisation, Dice and area. Row 4 is the only empty segmentation prediction.')



def faith_plot():
    settings=json.loads((OUT/'faith_settings.json').read_text())
    rows=[json.loads(s) for s in (OUT/'curves.jsonl').read_text().splitlines()]
    f=json.loads((OUT/'faith_summary.json').read_text())
    x=settings['fractions']
    fig=page('Faithfulness against random pixel rankings',
        f"{settings['n']} scans per model   /   20 steps   /   Gaussian blur σ = 5 px   /   Three random permutations per scan, shared across models",(13.8,8.6))
    handles=[Line2D([],[],ls=style,lw=2.5,color=col,label=m+'  '+label)
             for m,col in zip(NAMES,COLORS) for label,style in [('Grad-CAM','-'),('Random','--')]]
    fig.legend(handles=handles,bbox_to_anchor=(.04,.80),loc='center left',frameon=False,ncol=4)
    for i,task in enumerate(['cls','seg']):
        for j,action in enumerate(['del','ins']):
            ax=fig.add_axes([.085+.465*j,.48-.337*i,.388,.216])
            heading=['Classification','Segmentation'][i]+'   /   '+['Deletion ↓','Insertion ↑'][j]
            ax.set_title(heading,loc='left',pad=10)
            for mi,(m,col) in enumerate(zip(NAMES,COLORS)):
                curves=np.asarray([[v[action+'_curve'] for v in r['curves'][task].values()] for r in rows if r['model']==m])
                cam=curves[:,0].mean(0)
                rand=curves[:,1:].mean((0,1))
                ax.plot(x,rand,'--',color=col,lw=1.9,alpha=.85)
                ax.plot(x,cam,'-',color=col,lw=2.3)
                u=f['models'][m]['means']
                k=task+'_'+action
                txt=f"{m}   {u[k+'_gradcam']:.4f}  /  {u[k+'_random']:.4f}"
                ax.text(.002+.52*mi,-.255,txt,color=col,weight='bold',transform=ax.transAxes,fontsize=10)
            ax.grid(color=GRID,alpha=.8)
            ax.set_xlim(0,1)
            ax.set_ylim(*[(.51,.75),(.86,.98)][i])
            ax.set_xticks(np.linspace(0,1,5))
            ax.xaxis.set_major_formatter(PercentFormatter(1,0))
            if j==0: ax.set_ylabel(['Class probability','Mean region probability'][i],fontsize=10)
    finish(fig,'05_faithfulness','Horizontal axis shows the fraction replaced. AUC pairs give Grad-CAM / random. Lower deletion and higher insertion favour the ranking.')

def diagnostic_plot():
    diag=json.loads((OUT/'diagnostics.json').read_text())
    f=json.loads((OUT/'faith_summary.json').read_text())['models']['E6']
    u=diag['overall']
    auc=diag['classification_perturbation']['auc']
    fig=page('E6 classification: what changes after mask weighting?',
       'The logits are unchanged. Only the source of the ranking varies. The projected mask uses no class gradients.',(14,9.3))
    key(fig,['Proposal layer','Diagnostic CAMs','Mask-only control'],[ORANGE,BLUE,TEAL])
    labels=['Pre-gating','Frozen mask gradient','Post-gating','Mask weights only']
    names=['pre','frozen','post','weight_only']
    for j,(field,title) in enumerate([('epg','Lesion energy'),('cam_iou','CAM-IoU'),('del','Deletion AUC ↓'),('ins','Insertion AUC ↑')]):
        ax=fig.add_axes([.18+.205*j,.493,.16,.218])
        ax.set_title(title,loc='left',pad=15)
        ax.set_ylim(3.5,-.5)
        ax.set_yticks(range(4),labels if j==0 else ['']*4)
        if j<2:
            ref=a.lesion_area_frac.mean()
            vals=[u[field+'_'+name] for name in names]
            ax.set_xlim(0,.93)
            ax.set_xticks([0,.2,.4,.6,.8])
        else:
            ref=f['means']['cls_'+field+'_random']
            vals=[f['means']['cls_'+field+'_gradcam']]+[auc[field+'_auc_'+name] for name in names[1:]]
            lo=min(vals+[ref]); hi=max(vals+[ref])
            span=max(.02,hi-lo)
            ax.set_xlim(lo-.15*span,hi+.58*span)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.tick_params(axis='x',labelsize=9)
        ax.axvline(ref,ls='--',color=GREY)
        ax.grid(axis='x',color=GRID)
        ax.set_xlabel(('Uniform' if j<2 else 'Random')+f'  {ref:.4f}',labelpad=9)
        for y,(v,col) in enumerate(zip(vals,[ORANGE,BLUE,BLUE,TEAL])):
            ax.scatter(v,y,s=65,color=col)
            ax.annotate(f'{v:.4f}',(v,y),xytext=(8,0),textcoords='offset points',va='center',weight='bold',color=col,fontsize=10)
    info=diag['classification_perturbation']['by_target_ci']
    fig.text(.045,.365,'AUC gain over random by original prediction',fontsize=14,weight='bold')
    fig.text(.045,.328,'Positive values favour the ranking. Intervals resample patients. The model is held fixed.',fontsize=10.5,color=MUTED)
    for j,(act,title) in enumerate([('del','Deletion   ·   random − ranked'),('ins','Insertion   ·   ranked − random')]):
        ax=fig.add_axes([.18+.41*j,.148,.362,.12])
        ax.set_title(title,loc='left',fontsize=11,pad=8)
        ax.axvline(0,color=GREY,ls='--')
        ax.grid(axis='x',color=GRID,lw=.7)
        ax.set_xlim(-.08,.22)
        ax.set_ylim(1.52,-.52)
        ax.set_yticks([0,1],[f"{label}  (n = {info[str(i)]['images']})" for i,label in enumerate(['Predicted benign','Predicted malignant'])] if j==0 else ['',''],fontsize=10)
        ax.tick_params(axis='x',labelsize=9)
        for i in [0,1]:
            for row,(name,col) in enumerate(zip(['pre','post','weight_only'],[ORANGE,BLUE,TEAL])):
                g=info[str(i)]['gains'][act+'_'+name+'_vs_random']
                ax.plot([g['lo'],g['hi']],[i+(row-1)*.235]*2,color=col,lw=1.8)
                ax.scatter(g['delta'],i+(row-1)*.235,color=col,s=29,zorder=3)
    finish(fig,'06_mechanism','Lower panels show pre-gating (orange), post-gating (blue) and mask only (green) with 95% intervals. Only pre-gating is the formal result.')

if __name__=='__main__':
    sampling()
    benchmark()
    stratified()
    qualitative()
    faith_plot()
    diagnostic_plot()
