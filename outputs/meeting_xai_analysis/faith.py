"""Both tasks, 3 paired random orders. The full workflow is fold1.py --all."""
from fold1 import OUT, MODELS, load, dataset, explain, save, torch, np, pd, time, json
from xai.gradcam import paired_faithfulness
SEED=20261215

def diagnostic(d,n=64):
    # Random patient order within device x true label, round robin without replacement.
    groups=[list(v.index) for _,v in d.sample(frac=1,random_state=SEED).groupby(['Device','label_bin'])]
    patients=set()
    selected=[]
    while any(groups) and len(selected)<n:
        for group in groups:
            while group:
                i=group.pop()
                if d.at[i,'Case'] not in patients:
                    patients.add(d.at[i,'Case'])
                    selected.append(i)
                    break
            if len(selected)==n: break
    return selected

def measure(model,ds,i,b):
    x=ds[i][0][None].cuda()
    p,c,pred,cams=explain(model,x)
    f,result=paired_faithfulness(model,x,cams,[SEED,i],b)
    assert abs(result['cls']['gradcam']['del_curve'][0]-max(p,1-p))<.001
    return f,result

def run(full=False):
    d,ds=dataset()
    models={name:load(name) for name in MODELS}
    subset=diagnostic(d)
    info=dict(context='Exploratory Scratch Fold 1, used for selection',seed=SEED,
              random='PCG64 [seed, fold row], 3 permutations shared across heads and models',
              sigma=5,K=20,precision='FP32',benchmark={},diagnostic_rule='64 distinct cases, shuffled device x label round robin')
    for name,model in models.items():
        timings={}
        for b in (4,8,16):
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                measure(model,ds,0,b)
                t=time.perf_counter()
                for i in [1,2]:
                    measure(model,ds,i,b)
                elapsed=(time.perf_counter()-t)/2
                peak=torch.cuda.max_memory_reserved()/2**20
                print(name,b,elapsed,peak,flush=True)
                if torch.cuda.mem_get_info()[0]>300*2**20:
                    timings[b]=dict(seconds=elapsed,peak_reserved_MiB=peak)
            except torch.cuda.OutOfMemoryError:
                print('OOM',b)
        best=min(timings,key=lambda b:timings[b]['seconds'])
        info['benchmark'][name]=dict(timings=timings,batch=best)
    estimate=sum(v['timings'][v['batch']]['seconds'] for v in info['benchmark'].values())*len(d)
    print('Estimated seconds',estimate,flush=True)
    order=subset+[i for i in d.index if i not in subset] if full or estimate<1040 else subset
    info.update(estimated_full_seconds=estimate,n=len(order),indices=order,fractions=(np.rint(np.linspace(0,65536,21))/65536).tolist())
    save('faith_settings.json',info)
    t=time.perf_counter()
    with (OUT/'curves.jsonl').open('w',encoding='utf8') as file:
        for j,i in enumerate(order):
            for name,model in models.items():
                b=info['benchmark'][name]['batch']
                f,res=measure(model,ds,i,b)
                assert f==info['fractions']
                print(json.dumps(dict(idx=i,ID=d.at[i,'ID'],model=name,curves=res),allow_nan=False),file=file,flush=True)
            if (j+1)%20==0:
                print(j+1,time.perf_counter()-t,flush=True)
    info['elapsed_seconds']=time.perf_counter()-t
    save('faith_settings.json',info)
if __name__=='__main__':
    run()

def validate():
    """Compare batched perturbation with the unchanged scalar implementation."""
    from xai.gradcam import DualLevelGradCAM,compute_deletion_insertion_auc
    q=pd.read_csv(OUT/'localisation.csv')
    settings=json.loads((OUT/'faith_settings.json').read_text())
    d,ds=dataset()
    checks=[]
    for name in MODELS:
        model=load(name)
        for i in [0,int(q.loc[q.pred_pixels==0,'idx'].iloc[0])]:
            x=ds[i][0][None].cuda()
            f,res=measure(model,ds,i,settings['benchmark'][name]['batch'])
            rng=np.random.default_rng([SEED,i])
            order=rng.permutation(256*256)
            ranks=np.zeros_like(order,dtype=float)
            ranks[order]=np.arange(len(order),0,-1)
            for task in ['cls','seg']:
                cam,_=DualLevelGradCAM(model).compute(x,task=task)
                for method,rank in [('gradcam',cam),('random_0',ranks.reshape(256,256))]:
                    ref=compute_deletion_insertion_auc(model,x,rank,task)
                    assert f==ref['fractions']
                    diff=max(float(np.max(np.abs(np.subtract(ref[key],res[task][method][key]))))
                             for key in ('del_curve','ins_curve'))
                    gap=max(abs(ref[k+'_auc']-res[task][method][k[:3]+'_auc']) for k in ['deletion','insertion'])
                    checks.append(dict(model=name,ID=d.at[i,'ID'],task=task,method=method,max_score_error=diff,max_auc_error=gap))
                    print(checks[-1],flush=True)
    save('scalar_check.json',checks)
    assert max(r['max_auc_error'] for r in checks)<.001
