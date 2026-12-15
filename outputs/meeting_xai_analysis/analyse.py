"""Summarise paired image means with patient-cluster bootstrap intervals. No training."""
from pathlib import Path
from importlib.metadata import version
import sys, json, hashlib
import pandas as pd
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
OLD=ROOT/'outputs/prototype_fold1'
SPLIT=ROOT/'data/splits/busbra_audited_5fold.csv'
SEED=20261215
METRICS=['epg_cls','cam_iou_cls','epg_seg','cam_iou_seg']
def save(name,result):
    (OUT/name).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')

def audit():
    raw=ROOT/'data/raw'
    official=pd.read_csv(raw/'BUS-BRA/BUSBRA/5-fold-cv.csv')
    allbra=pd.read_csv(SPLIT)
    assert allbra.set_index('ID').audit_fold.sort_index().equals(official.set_index('ID').kFold.sort_index())
    busi=raw/'BUSI/BUSI'
    ext=pd.read_csv(ROOT/'data/splits/busi_audited_external.csv')
    seen={}
    conflicts=[]
    paths=sorted((busi/'images').glob('*.png'))
    for path in paths:
        md5=hashlib.md5(path.read_bytes()).hexdigest()
        if md5 in seen:
            ids=[seen[md5],path.name]
            a,b=[np.asarray(Image.open(busi/'labels'/s).convert('L'))>0 for s in ids]
            conflicts.append(dict(pair=ids,md5=md5,byte_equal=path.read_bytes()==(path.parent/ids[0]).read_bytes(),
                foreground=[int(a.sum()),int(b.sum())],xor_pixels=int((a^b).sum()),
                mask_dice=2*(a&b).sum()/(a.sum()+b.sum()),
                retained=[s for s in ids if Path(s).stem in set(ext.ID)]))
        else: seen[md5]=path.name
    assert set(ext.ID)=={Path(s).stem for s in seen.values()}
    return dict(busbra_images=len(allbra),patients=allbra.Case.nunique(),devices=allbra.Device.nunique(),
                leaked_cases=int((allbra.groupby('Case').audit_fold.nunique()>1).sum()),
                busi_raw=len(paths),busi_unique=len(seen),duplicates=conflicts)

def paired_ci(values,patients):
    # Paired difference per image. Resample whole patient clusters and keep every scan.
    tmp=values.copy()
    tmp['count']=1
    agg=tmp.groupby(np.asarray(patients)).sum()
    rng=np.random.default_rng(SEED)
    n=len(agg)
    w=rng.multinomial(n,np.ones(n)/n,size=10000)
    sums=w@agg.to_numpy()
    lo,hi=np.quantile(sums[:,:-1]/sums[:,[-1]],[.025,.975],axis=0)
    return {k:dict(delta=float(values[k].mean()),lo=l,hi=h,patient_equal_mean=float((agg[k]/agg['count']).mean()))
            for k,l,h in zip(values,lo,hi)}

def stats(g):
    fields=METRICS+['lesion_area_frac','all_zero_cam_cls','all_zero_cam_seg','dice','correct','confidence']
    return dict(images=len(g),patients=g.Case.nunique(),**g[fields].mean().to_dict(),
        empty_predictions=int((g.pred_pixels==0).sum()),zero_overlap_cls=int((g.cam_iou_cls==0).sum()),
        zero_overlap_seg=int((g.cam_iou_seg==0).sum()),epg_cls_over_uniform=g.epg_cls.mean()/g.lesion_area_frac.mean(),
        frac_epg_cls_above_uniform=(g.epg_cls>g.lesion_area_frac).mean())

def summary():
    q=pd.read_csv(OUT/'localisation.csv')
    assert len(q)==752 and not q.isna().any().any()
    a,b=[q[q.model==m].set_index('ID') for m in ['E3','E6']]
    assert a.index.equals(b.index) and a.index.is_unique and (a.Case==b.Case).all()
    assert (q[METRICS+['dice','confidence','lesion_area_frac']].apply(lambda col:col.between(0,1))).all().all()
    assert (q.pred_class==(q.p_malignant>=.5)).all()
    q['area_bin']=pd.cut(q.lesion_area_frac,[0,.02,.05,.10,.20,1],labels=['<=2%','2-5%','5-10%','10-20%','>20%'])
    q['paired_targets']=q.ID.map(a.pred_class.astype(str)+'/'+b.pred_class.astype(str))
    rows=[]
    results={}
    history=json.loads((OLD/'prototype_fold1_summary.json').read_text())
    from sklearn.metrics import roc_auc_score, f1_score
    data=pd.read_csv(SPLIT).query("audit_fold==1").reset_index(drop=True)
    for i,path in enumerate(data.mask_path):
        with Image.open(path) as im:
            gt=np.asarray(im.convert('L').resize((256,256),Image.Resampling.NEAREST))>0
        assert abs(gt.mean()-a.lesion_area_frac.iloc[i])<1e-12
    for name,g in q.groupby('model'):
        assert g.ID.tolist()==data.ID.tolist() and g.true_class.tolist()==data.label_bin.tolist()
        assert np.allclose(g.lesion_area_frac,a.lesion_area_frac,atol=1e-12,rtol=0)
        old=g[g.original20]
        assert all(round(old[k].mean(),4)==history[name+'_xai_subset20'][k] for k in METRICS)
        results[name]=dict(original20=stats(old),full=stats(g),remaining=stats(g[~g.original20]))
        records=json.loads((OLD/f'{name}_history.json').read_text())
        best=max(records,key=lambda r:r['selection_score'])
        assert best['epoch']==history[name+'_busbra_val']['epoch']
        results[name]['quality_control']=dict(checkpoint_epoch=best['epoch'],training_epochs=len(records),
            fp32_roc_auc=roc_auc_score(g.true_class,g.p_malignant),fp32_f1=f1_score(g.true_class,g.pred_class),
            historical_amp={k:history[name+'_busbra_val'][k] for k in ['roc_auc','dice','f1']})
        for field in ['true_class','Device','BIRADS','area_bin','correct','pred_class','paired_targets','original20']:
            for label,sub in g.groupby(field,observed=True):
                rows.append(dict(model=name,group=field,level=str(label),**stats(sub)))
    pd.DataFrame(rows).to_csv(OUT/'strata.csv',index=False)
    def sample(g):
        return dict(images=len(g),patients=g.Case.nunique(),devices=g.Device.value_counts().to_dict(),
                    BIRADS=g.BIRADS.value_counts().to_dict(),native_fraction=g.native_area_frac.mean(),
                    uniform_256=g.lesion_area_frac.mean())
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [SPLIT,OLD/'E3_best.pt',OLD/'E6_best.pt']}
    out=dict(status='Exploratory Scratch Fold 1 validation, previously used for checkpoint selection',
         initial_analysis_started_local='2026-12-15T13:19:24+08:00',sha256=hashes,python=sys.version,
         packages={k:version(k) for k in ['torch','torchvision','numpy','pandas','scipy','pillow','matplotlib','scikit-learn']},
         device=history['device'],thresholds=dict(seg=.5,cls=.5,cam=.5),precision='FP32',
         audit=audit(),sample=dict(original20=sample(a[a.original20]),full=sample(a)),
         image_means=results,bootstrap='E6 minus E3, image means, paired patient clusters, percentile 95%, 10000 draws, seed 20261215, no refitting',
         paired=paired_ci(b[METRICS]-a[METRICS],a.Case))
    agree=a.pred_class==b.pred_class
    out['same_target']={}
    for label,mask in [('both_benign',agree&(a.pred_class==0)),('both_malignant',agree&(a.pred_class==1)),('all_agree',agree),('disagree',~agree)]:
        left,right=a.loc[mask],b.loc[mask]
        out['same_target'][label]=dict(E3=stats(left),E6=stats(right),
            paired=paired_ci(right[METRICS]-left[METRICS],left.Case))
    print(out['audit'],out['paired'],out['sample'],flush=True)
    save('summary.json',out)



def faith_summary():
    settings=json.loads((OUT/'faith_settings.json').read_text())
    x=np.asarray(settings['fractions'])
    assert len(x)==21 and x[0]==0 and x[-1]==1 and (np.diff(x)>0).all()
    records=[json.loads(s) for s in (OUT/'curves.jsonl').read_text().splitlines()]
    assert len(records)==2*settings['n']
    loc=pd.read_csv(OUT/'localisation.csv').set_index(['model','ID'])
    rows=[]
    expected=set(settings['indices'])
    for rec in records:
        m=rec['model']
        img=rec['ID']
        orig=loc.loc[(m,img)]
        assert rec['idx']==orig.idx and rec['idx'] in expected
        row=dict(model=m,ID=img,idx=rec['idx'],Case=int(orig.Case),original20=bool(orig.original20),
                 pred_class=int(orig.pred_class),true_class=int(orig.true_class))
        for task in ['cls','seg']:
            groups=rec['curves'][task]
            assert list(groups)==['gradcam','random_0','random_1','random_2']
            for action in ['del','ins']:
                key=task+'_'+action
                ys=np.array([r[action+'_curve'] for r in groups.values()])
                assert ys.shape==(4,21) and (ys>=0).all() and (ys<=1).all()
                assert (ys[:,[0,-1]]==ys[0,[0,-1]]).all()
                if action=='del':
                    endpoints=ys[0,[0,-1]]
                    if task=='cls':
                        assert abs(endpoints[0]-orig.confidence)<.001
                else:
                    assert np.array_equal(ys[0,[0,-1]],endpoints[::-1])
                auc=np.trapz(ys,x,axis=1)
                assert np.max(np.abs(auc-[r[action+'_auc'] for r in groups.values()]))<1e-12
                row[key+'_gradcam']=auc[0]
                row[key+'_random']=auc[1:].mean()
                # Positive means the proposal ranking is more faithful.
                row[key+'_gain']=(auc[0]-auc[1:].mean())*(1 if action=='ins' else -1)
        rows.append(row)
    z=pd.DataFrame(rows).sort_values(['model','idx'])
    assert not z.duplicated(['model','ID']).any()
    z.to_csv(OUT/'faith_auc.csv',index=False)
    fields=list(z.columns[7:])
    gains=[k for k in fields if k.endswith('_gain')]
    out=dict(scope=settings['context'],images_per_model=settings['n'],patients=z.Case.nunique(),
         curves_verified=len(records)*16,definition='Gain = random minus Grad-CAM for deletion, Grad-CAM minus random for insertion. Mean of 3 random AUCs within image.',
         interval='Patient cluster percentile 95%, 10000 paired draws, fixed rankings and checkpoints, descriptive',
         models={})
    hist=json.loads((OLD/'prototype_fold1_summary.json').read_text())
    for m,g in z.groupby('model'):
        old=g[g.original20]
        res=dict(means=g[fields].mean().to_dict(),gain_ci=paired_ci(g[gains],g.Case),
                 by_pred_class=g.groupby('pred_class')[fields].mean().T.to_dict(),
                 by_true_class=g.groupby('true_class')[fields].mean().T.to_dict())
        res['gain_by_target']={int(c):dict(images=len(gg),patients=gg.Case.nunique(),ci=paired_ci(gg[gains],gg.Case))
                               for c,gg in g.groupby('pred_class')}
        if len(old)==20:
            res['old20_discrepancy']={k:old[t+'_'+u+'_gradcam'].mean()-hist[m+'_xai_subset20'][k]
                for t in ['cls','seg'] for u in ['del','ins'] for k in [u+'_auc_'+t]}
        out['models'][m]=res
        print(m,res['means'],res['gain_ci'],res.get('old20_discrepancy'))
    e3,e6=[z[z.model==m].set_index('ID') for m in ['E3','E6']]
    assert e3.index.equals(e6.index)
    out['gain_E6_minus_E3']=paired_ci(e6[gains]-e3[gains],e3.Case)
    same=e3.pred_class==e6.pred_class
    out['same_target']={}
    for label,mask in [('both_benign',same&(e3.pred_class==0)),('both_malignant',same&(e3.pred_class==1)),('all_agree',same)]:
        l,r=e3.loc[mask],e6.loc[mask]
        out['same_target'][label]=dict(images=len(l),patients=l.Case.nunique(),
            E3=l[fields].mean().to_dict(),E6=r[fields].mean().to_dict(),
            paired_gain_E6_minus_E3=paired_ci(r[gains]-l[gains],l.Case))
    out['old20_match_4dp']=all('old20_discrepancy' in m and all(abs(x)<.00005 for x in m['old20_discrepancy'].values()) for m in out['models'].values())
    save('faith_summary.json',out)


def diagnostic_summary():
    settings=json.loads((OUT/'faith_settings.json').read_text())
    x=np.asarray(settings['fractions'])
    e6=pd.read_csv(OUT/'faith_auc.csv').query("model=='E6'").set_index('ID')
    records=[json.loads(s) for s in (OUT/'diagnostic_curves.jsonl').read_text().splitlines()]
    assert [r['ID'] for r in records]==list(e6.index)
    original={r['ID']:r['curves']['cls']['gradcam'] for r in map(json.loads,(OUT/'curves.jsonl').read_text().splitlines()) if r['model']=='E6'}
    df=pd.read_csv(OUT/'diagnostics.csv').set_index('ID')
    gains={}
    for action in ['del','ins']:
        sign=1 if action=='ins' else -1
        ref=e6['cls_'+action+'_random']
        for name in ['post','frozen','weight_only']:
            ys=np.asarray([r['curves'][name][action+'_curve'] for r in records])
            assert ys.shape==(len(e6),21) and (ys>=0).all() and (ys<=1).all()
            endpoints=np.asarray([original[i][action+'_curve'] for i in e6.index])[:,[0,-1]]
            assert np.max(np.abs(endpoints-ys[:,[0,-1]]))<1e-4
            field=action+'_auc_'+name
            df[field]=np.trapz(ys,x,axis=1)
            assert np.max(np.abs(df[field]-[r['curves'][name][action+'_auc'] for r in records]))<1e-12
            gains[action+'_'+name+'_vs_random']=sign*(df[field]-ref)
            gains[action+'_'+name+'_vs_pre']=sign*(df[field]-e6['cls_'+action+'_gradcam'])
        gains[action+'_post_vs_weight_only']=sign*(df[action+'_auc_post']-df[action+'_auc_weight_only'])
    df.to_csv(OUT/'diagnostics.csv')
    out=json.loads((OUT/'diagnostics.json').read_text())
    out['classification_perturbation']=dict(scope='Diagnostic only. Same E6 target, K, blur, and original random control as formal evaluation.',
        gain='Positive favours the first method, lower deletion or higher insertion. Paired patient cluster bootstrap 95%.',
        auc=df.filter(like='_auc_').mean().to_dict(),paired=paired_ci(pd.DataFrame(gains),df.Case))
    out['classification_perturbation']['curves_verified']=len(records)*6
    out['classification_perturbation']['mean_gain_by_target']=pd.DataFrame(gains).groupby(e6.pred_class).mean().T.to_dict()
    out['classification_perturbation']['by_target_ci']={}
    for c,g in e6.groupby('pred_class'):
        target_gains=pd.DataFrame(gains).loc[g.index].copy()
        for act in ['del','ins']:
            target_gains[act+'_pre_vs_random']=g['cls_'+act+'_gain']
        out['classification_perturbation']['by_target_ci'][int(c)]=dict(images=len(g),patients=g.Case.nunique(),
            gains=paired_ci(target_gains,g.Case))
    save('diagnostics.json',out)



if __name__=='__main__':
    summary()
    faith_summary()
    diagnostic_summary()
