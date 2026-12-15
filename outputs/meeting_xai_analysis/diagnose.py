"""Optional E6 diagnostics. Compare layers/paths with identical forward scores."""
from fold1 import OUT, load, dataset, metrics, heat, F, torch, pd, np, save
from analyse import paired_ci

def diagnostic_maps(model,x):
    o=model(x,return_features=True)
    b=o['bottleneck']
    c=int(o['cls_prob'].item()>=.5)
    w=F.interpolate(o['seg_prob'],size=b.shape[-2:],mode='area')+model.cfg.eps_g
    weighted=b*w
    post_logits=model.cls_head(weighted.sum((2,3))/w.sum((2,3)))
    fixed=w.detach()
    detached_logits=model.cls_head((b*fixed).sum((2,3))/fixed.sum((2,3)))
    error=max((z-o['cls_logits']).abs().max().item() for z in (post_logits,detached_logits))
    assert error<1e-6
    # Gradient at weighted tensor only follows the numerator. Detach both uses of w
    # for the direct-only gradient at b, keeping forward values unchanged.
    post=heat(post_logits[0,c],weighted)
    grad,=torch.autograd.grad(detached_logits[0,c],b)
    raw=(grad.mean((2,3),keepdim=True)*b.detach()).sum(1,keepdim=True).relu()
    def up(t):
        return F.interpolate(t,(256,256),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
    frozen=up(raw)
    # At the bottleneck grid, beta_direct = (dz/dr)/N whereas beta_post =
    # (dz/dr)/sum(w). Positive w commutes with ReLU before interpolation.
    reconstructed=up(raw*fixed/fixed.mean())
    relative_error=float(np.max(np.abs(reconstructed-post))/max(float(post.max()),1e-12))
    assert relative_error<1e-4
    formal=heat(o['cls_logits'][0,c],b)
    return {'pre':formal,'post':post,'frozen':frozen,'weight_only':up(fixed)},error,relative_error

def run():
    d,ds=dataset()
    model=load('E6')
    base=pd.read_csv(OUT/'localisation.csv').query("model=='E6'").set_index('ID')
    rows=[]
    for i,r in d.iterrows():
        x,g,_=ds[i]
        cams,err,residual=diagnostic_maps(model,x[None].cuda())
        row=dict(ID=r.ID,Case=r.Case,pred_class=base.at[r.ID,'pred_class'],logit_max_error=err,post_relative_error=residual)
        for k,v in cams.items():
            loc=metrics(v,g[0].numpy())
            for m in ('epg','cam_iou','all_zero_cam'):
                row[m+'_'+k]=loc[m]
        rows.append(row)
    df=pd.DataFrame(rows).set_index('ID')
    repeat_error={}
    for m in ['epg','cam_iou']:
        repeat_error[m]=(df[m+'_pre']-base[m+'_cls']).abs().max()
        assert repeat_error[m]<1e-4
    df.to_csv(OUT/'diagnostics.csv')
    diffs=pd.DataFrame({k+'_minus_pre_'+m:df[m+'_'+k]-df[m+'_pre']
                        for m in ['epg','cam_iou'] for k in ['post','frozen']})
    out=dict(scope='Exploratory E6 Scratch Fold 1 only. Pre is formal. Post and frozen are diagnostics. Weight only uses the projected predicted mask with no class gradient.',
      post_reconstruction='Upsample(frozen_raw * w / mean(w)), max absolute residual divided by post peak',
      max_relative_error=df.post_relative_error.max(),
      repeat_max_abs_error=repeat_error,n=len(df),eps_g=model.cfg.eps_g,max_logit_error=df.logit_max_error.max(),
      overall=df.drop(columns=['Case','pred_class','logit_max_error']).mean().to_dict(),
      by_prediction=df.drop(columns=['Case','logit_max_error']).groupby('pred_class').mean().T.to_dict(),
      paired_cluster_ci95=paired_ci(diffs,df.Case))
    print(out)
    save('diagnostics.json',out)
if __name__=='__main__':
    run()


def diagnostic_faith():
    """Secondary analysis only. Compare E6 rankings against the SAME random controls."""
    import json,time
    from xai.gradcam import paired_faithfulness
    settings=json.loads((OUT/'faith_settings.json').read_text())
    d,ds=dataset()
    model=load('E6')
    b=settings['benchmark']['E6']['batch']
    start=time.perf_counter()
    with (OUT/'diagnostic_curves.jsonl').open('w',encoding='utf8') as f:
        for i in d.index:
            x=ds[i][0][None].cuda()
            cams,_,_=diagnostic_maps(model,x)
            del cams['pre']
            fractions,curves=paired_faithfulness(model,x,cams,[settings['seed'],i],b,
                                                 repeats=0,classification_only=True)
            assert fractions==settings['fractions']
            print(json.dumps(dict(ID=d.at[i,'ID'],curves=curves['cls']),allow_nan=False),file=f,flush=True)
            if (i+1)%50==0:
                print(i+1,time.perf_counter()-start,flush=True)
