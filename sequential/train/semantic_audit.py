"""Audits for the learned updates and interpolating target codec. No model required."""
from pathlib import Path
import csv,json
import numpy as np
from compare import save,ORDERS
P=Path(__file__).resolve().parent
def audit(root=P):
    folder=root/'semantic_stats';folder.mkdir(exist_ok=True)
    counts=[]; error=[];stat=[]; update=[];detail=[]
    for arm in 'FG':
        logs=[]
        for draw in range(3):
            for order in ORDERS:
                tag=f'd{draw}_{order}_{arm}'
                q=root/'base'/f'd{draw}_{order[0]}_quantization.csv'
                error.append(float(np.loadtxt(q,delimiter=',')[:,1].max()))
                before=root/'base'/f'd{draw}_{order[0]}_{arm}.npy'
                after=root/'results'/f'{tag}_mem.npy'
                for stage,fil in enumerate((before,after),1):
                    a=np.load(fil,allow_pickle=False)
                    assert a.nbytes==9216 and a.dtype==np.float32 and np.isfinite(a).all()
                    y=np.floor(a[:,:,0]).astype(int)
                    ref=np.concatenate([np.arange(32//stage)%(2 if t=='S' else 4) for t in order[:stage]])
                    assert (y==ref).all()
                    margin=4*np.tan(np.pi*(a[:,:,0].astype('d')-y-.5))
                    assert np.isfinite(margin).all()
                    if arm=='F':
                        if stage==1:
                            assert np.array_equal(a[:,:,1],np.load(root/'base'/f'd{draw}_{order[0]}_E.npy')[:,:,1])
                        assert (a[:,:,1]>=0).all()
                    counts.append(dict(tag=tag,after_stage=stage,size_bytes=a.nbytes,verified_y=y.size,
                                       lo=margin.min(),hi=margin.max(),min_aux=a[:,:,1].min(),max_aux=a[:,:,1].max()))
                with (root/'results'/f'{tag}_layers.csv').open() as f: rows=list(csv.DictReader(f))
                assert len(rows)==48
                for i,row in enumerate(rows):
                    assert int(row['layer'])==1+i%24 and int(row['stage'])==2+i//24
                    logs.append({k:float(v) for k,v in row.items()})
                    update.append(dict(tag=tag,**row))
                a=np.load(root/'base'/f'd{draw}_{order[0]}_{arm}.npy')
                b=np.load(after)
                assert np.array_equal(a[:,:16],b[:,:16])
                if arm=='G':
                    f=np.load(root/'base'/f'd{draw}_{order[0]}_F.npy')
                    assert np.array_equal(f[:,:,(0,2)],a[:,:,(0,2)])
        x={k:np.array([row[k] for row in logs]) for k in logs[0]}
        assert (x['actual']>0).all() and (x['corr']<=x['cap']+1e-8).all()
        assert (x['lock']<.001).all() and (x['cal']<.02).all()
        error.append(float(x['quant'].max()))
        stat.append(dict(method=arm,steps=len(logs),nonzero=(x['actual']>0).sum(),nonzero_correction=(x['corr']>0).sum(),smaller=(x['post']<x['pre']).sum(),at_cap=int(x['hit_limit'].sum()),
          mean_budget_percent=(100*x['corr']/x['cap']).mean(),mean_norm=x['actual'].mean(),mean_correction=x['corr'].mean(),min_step=x['actual'].min(),
          max_cal=x['cal'].max(),max_lock=x['lock'].max(),max_quant=max(error)))
        for l in range(25):
            ix=np.ones(len(logs),bool) if l==0 else x['layer']==l
            for feature in ('semantic','aux','format'):
                a=x['pre_'+feature][ix]
                b=x['post_'+feature][ix]
                detail.append(dict(method=arm,layer=l,feature=feature,mae_pre=a.mean(),mae_post=b.mean(),pct_change=100*(b.mean()/a.mean()-1),lower=(b<a).sum(),cases=len(a)))
    save(folder/'codec.csv',counts)
    save(folder/'training.csv',stat)
    save(folder/'within_layer.csv',detail)
    save(folder/'updates.csv',update)
    print(stat)
    if (folder/'merged.json').is_file():
        d=json.loads((folder/'merged.json').read_text())
        print('Dense cross-check',len(d),sum(len(r['ids']) for r in d),'tokens',sum(len(w['actual']) for r in d for w in r['probes']),'probes')
        assert all(x['token']==x['expected'] and x['choice']==x['expected_choice'] for x in d)
        assert all(y['actual']==y['expected'] for x in d for y in x['probes'])
if __name__=='__main__':audit()
