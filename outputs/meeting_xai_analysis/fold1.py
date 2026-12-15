"""Run fold1.py for localisation, or fold1.py --all for the full Scratch analysis (replaces this analysis only)."""
from pathlib import Path
import sys, time, json
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0,str(ROOT))
from train.run_busbra_prototype import CachedBUSDataset
from models.scaf_unet import build_model
from xai.gradcam import compute_epg_and_cam_iou
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd


OLD = ROOT/'outputs/prototype_fold1'
SPLIT = ROOT/'data/splits/busbra_audited_5fold.csv'
MODELS = ('E3','E6')
torch.set_num_threads(4)
def dataset():
    d=pd.read_csv(SPLIT).query('audit_fold==1').reset_index(drop=True)
    d['original20']=d.groupby('label_bin').cumcount()<10
    assert len(d)==376 and d.ID.is_unique
    return d,CachedBUSDataset(d.image_path.tolist(),d.mask_path.tolist(),d.label_bin.tolist())

def load(name):
    model=build_model(name,pretrained=False)
    state=torch.load(OLD/f'{name}_best.pt',map_location='cpu',weights_only=True)
    assert set(state)==set(model.state_dict())
    print(name,model.load_state_dict(state,strict=True),flush=True)
    return model.cuda().eval()

def heat(score,feat,retain=False):
    grad,=torch.autograd.grad(score,feat,retain_graph=retain)
    raw=(grad.mean((2,3),keepdim=True)*feat.detach()).sum(1,keepdim=True).relu()
    return F.interpolate(raw,(256,256),mode='bilinear',align_corners=False)[0,0].cpu().numpy()

def explain(model,x):
    o=model(x,return_features=True)
    p=o['cls_prob'].item()
    c=int(p>=.5)
    prob=o['seg_prob'][0,0].detach()
    pred=prob>=.5
    region=pred.clone()
    if not region.any():
        region.view(-1)[prob.argmax()]=True
    cls=heat(o['cls_logits'][0,c],o['bottleneck'],True)
    seg=heat(o['seg_logits'][0,0][region].mean(),o['dec_penultimate'])
    return p,c,pred.cpu().numpy(),dict(cls=cls,seg=seg)

def metrics(cam,g):
    assert np.isfinite(cam).all() and cam.min()>=0
    # Do not conflate very small positive maps with zero.
    if 0<cam.max()<=1e-12:
        cam=cam/cam.max()
    return compute_epg_and_cam_iou(cam,g,.5)

def save(name,stuff):
    (OUT/name).write_text(json.dumps(stuff,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf8')

def run():
    models={m:load(m) for m in MODELS}
    d,ds=dataset()
    rows=[]
    for name,model in models.items():
        t=time.perf_counter()
        for i,r in d.iterrows():
            x,g,y=ds[i]
            p,c,pred,cams=explain(model,x[None].cuda())
            g=g[0].numpy()>0
            row=dict(model=name,idx=i,ID=r.ID,Case=r.Case,Device=r.Device,BIRADS=r.BIRADS,
                original20=r.original20,native_area_frac=r.lesion_area_frac,true_class=int(y),pred_class=c,
                p_malignant=p,confidence=max(p,1-p),correct=c==int(y),pred_pixels=int(pred.sum()),
                dice=2*(g&pred).sum()/(g.sum()+pred.sum()),lesion_area_frac=g.mean())
            for task,cam in cams.items():
                a=metrics(cam,g)
                for key in ('epg','cam_iou','all_zero_cam'):
                    row[key+'_'+task]=a[key]
            rows.append(row)
            if (i+1)%100==0 or i==len(d)-1:
                print(name,i+1,time.perf_counter()-t,flush=True)
    q=pd.DataFrame(rows)
    q.to_csv(OUT/'localisation.csv',index=False)
    print(q.groupby('model').mean(numeric_only=True).T)
    print(q[q.original20].groupby('model').mean(numeric_only=True).T)

if __name__=='__main__':
    run()

    from analyse import summary,faith_summary,diagnostic_summary
    summary()
    if '--all' in sys.argv:
        import faith,diagnose
        faith.run(full=True)
        faith.validate()
        faith_summary()
        diagnose.run()
        diagnose.diagnostic_faith()
        diagnostic_summary()
        import figures
        figures.sampling()
        figures.benchmark()
        figures.stratified()
        figures.qualitative()
        figures.faith_plot()
        figures.diagnostic_plot()
