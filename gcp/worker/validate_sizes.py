"""Recheck all local steps, buffers, data pairing and the independent dense decoder."""
from pathlib import Path
import numpy as np, json, csv, argparse
from stats_sizes import available, SIZES, METHODS,ORDERS,write
root=Path(__file__).resolve().parent
def validate(size):
    folder=root/('m'+size)
    cfg=json.load(open(folder/'config.json'))
    n=cfg['text_config']['num_hidden_layers']
    assert n==SIZES[size+'B'][0]
    assert cfg['tie_word_embeddings']==(size!='9')
    digest='5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
    unique=[x['lfs']['sha256'] for x in json.load(open(folder/'meta.json'))['siblings'] if x['rfilename']=='tokenizer.json']
    assert unique==[digest]
    assert available(folder/'scores')==[15]*3
    init=json.load(open(folder/'check/initial.json'))
    assert init['top_agree']==6 and max(init['max_relative'])<1e-3
    checks=[]
    for m in METHODS:
        logs=[];dense=[];recorded=[]
        for o in ORDERS:
            for d in range(3):
                tag=f'd{d}_{o}_{m}'
                mem=np.load(folder/'logs'/(tag+'_targets.npy'))
                assert mem.shape==(2,n,32,3) and mem.dtype==np.float32 and np.isfinite(mem).all()
                assert np.array_equal(mem[0,:,:16],mem[1,:,:16]) and not np.array_equal(mem[0,:,16:],mem[1,:,16:])
                if m=='D':
                    assert mem.min()>=0 and mem.max()<=1.415
                    assert (mem.sum(axis=-1)/2-mem.max(axis=-1)).min()>-1e-5
                if m=='E':assert mem.min()>=0 and mem[...,2].max()<=7.001
                recorded.append(mem[0].nbytes)
                with open(folder/'logs'/(tag+'.csv')) as f:
                    steps=[{k:float(z) for k,z in x.items()} for x in csv.DictReader(f)]
                assert [(r['stage'],r['layer']) for r in steps]==[(i,j+1) for i in [2,3] for j in range(n)]
                for r in steps:
                    assert np.isfinite(list(r.values())).all() and r['actual']>0
                    assert r['corr']<=r['cap']+1e-8 and r['post']<=r['pre']+1e-8
                    assert r['cal']<.02 and r['lock']<.001
                    assert abs(r['cap']-r['proposal']*(.003 if r['layer']==n else .03))<1e-8
                logs+=steps
                if d==0:dense.append(json.load(open(folder/'check'/(tag+'.json'))))
        assert set(recorded)=={n*32*12}
        rec=dict(size=size+'B',method=m,steps=len(logs),budget_bytes=recorded[0],active=sum(r['corr']>0 for r in logs),
                 lower=sum(r['post']<r['pre'] for r in logs),at_cap=sum(r['hit_limit'] for r in logs),
                 max_lock=max(r['lock'] for r in logs),max_cal=max(r['cal'] for r in logs),
                 samples=sum(t['n'] for t in dense),match_top=sum(t['top'] for t in dense),
                 match_probes=sum(t['probes'] for t in dense),max_rel=max(t['max_relative'] for t in dense))
        print(rec);checks.append(rec)
    return checks
if __name__=='__main__':
    import sys
    sizes=sys.argv[1:] or ['2','4','9']
    checks=[r for size in sizes for r in validate(size)]
    write(root/'analysis','checks',checks)
