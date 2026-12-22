"""Recompute paired Qwen size comparisons; no model, GPU or network required.

python stats_sizes.py                  # final inference for complete sizes + descriptive interim
python stats_sizes.py --interim-only   # descriptive summaries only; no significance decisions
python stats_sizes.py --old ../src/budget3 --dest analysis

The 0.8B reference requires the original scores and two route-level CSVs under
analysis, sensitivity_by_route and output_counts_by_route. Other sizes use
scores/d{draw}_{order}_{method}.npz including token, before_orth and after_orth.
All rates are percentages; contrasts are percentage points. The overall and
by-order interim means cover only complete 15-run training draws. by_draw
and by_route identify which draws were used. Do not interpret interim means
as matched acquisition or evidence of a confirmed benefit.
"""
from pathlib import Path
import argparse
import csv
import os
import tempfile
import compare as cp
import score_probes as sp
from compare import np

HERE=Path(__file__).resolve().parent
SIZES={'0.8B':(24,(8,16,23)),'2B':(24,(8,16,23)),'4B':(32,(11,21,31)),'9B':(32,(11,21,31))}
METHODS=cp.METHODS
ORDERS=cp.ORDERS
DRAW=range(3)
SIMPLE=('summary','by_order','by_draw','by_route')
ALL=SIMPLE+('contrasts','acquisition','discordant','output_counts','output_counts_by_route')
META=('size','depth','layers','n_draws','n_paths')
ORTH=('before_orth','after_orth','ret_orth')
AUX=('before_centroid','after_centroid','ret_centroid',*ORTH,'ridge_same','ridge_rms_shift')
TOK=('n0','correct','wrong','invalid')
HEAD=(*META,'method',*cp.NEW,'before','after','drop','ret')
HEADERS={k:(*HEAD,'order','draw') for k in SIMPLE}
HEADERS.update(contrasts=(*META,'method','ref','metric','diff','lo_adj','hi_adj','lo40','hi40'),
               acquisition=(*META,'method','ref','metric','diff','equiv'),
               discordant=(*META,'method','ref','metric','eligible'),
               output_counts=(*META,'method',*TOK),
               output_counts_by_route=(*META,'method','draw','order',*TOK))

def set_depth(size):
    depth,layers=SIZES[size]
    cp.LAYERS=layers
    cp.FIELDS=cp.NEW+('before','after','drop','ret')+tuple(
        f'{p}{l}' for p in ('ret','before','after') for l in layers
    )+('full0','full1','ret_full','choice0','choice1','ret_choice')
    return dict(size=size,depth=depth,layers='-'.join(map(str,layers)))

def read(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def write(folder,name,rows):
    folder.mkdir(exist_ok=True,parents=True)
    keys=list(dict.fromkeys(k for row in rows for k in row)) if rows else HEADERS[name]
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',newline='',dir=folder,delete=False) as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name,folder/(name+'.csv'))

def write_group(dest,group):
    for name,rows in group.items():
        write(dest,name,rows)

def filename(d,o,m):
    return f'd{d}_{o}_{m}.npz'

def available(scores):
    """Files are counted per training draw. No single task order is cherry-picked."""
    return [sum((scores/filename(d,o,m)).is_file() for o in ORDERS for m in METHODS)
            for d in DRAW]

def describe(scores,draws):
    # Unit weights ensure exactly the same denominators as the comparison code.
    keep=(*cp.NEW,'before','after','drop','ret','ret_full','ret_choice')
    init=np.ones((1,192));new={t:np.ones((1,128)) for t in cp.NCLASS}
    values=np.stack([[cp.path_estimates(cp.load_path(scores,d,o),o,init,new)[0] for o in ORDERS]
                     for d in draws])
    group={name:[] for name in SIMPLE}
    def add(name,vals,m,**kw):
        group[name].append(dict(method=m,**kw,**{k:vals[cp.FIELDS.index(k)] for k in keep}))
    for i,m in enumerate(METHODS):
        v=values[:,:,i,:]
        add('summary',v.mean((0,1)),m)
        for di,d in enumerate(draws):
            add('by_draw',v[di].mean(0),m,draw=d)
            for oi,o in enumerate(ORDERS):
                add('by_route',v[di,oi],m,draw=d,order=o)
        for oi,o in enumerate(ORDERS):
            add('by_order',v[:,oi].mean(0),m,order=o)
    return group

def auxiliary(z,what):
    a,b=(np.asarray(z[k+'_'+what]) for k in ('before','after'))
    if any(x.shape!=(3,192) or not np.isin(x,[0,1]).all() for x in (a,b)):
        raise ValueError('invalid auxiliary outcome '+what)
    a,b=a.astype(bool),b.astype(bool)
    ret=np.mean((a&b).sum(1)/a.sum(1)) if a.any(1).all() else np.nan
    return {k+'_'+what:100*x for k,x in zip(('before','after','ret'),(a.mean(),b.mean(),ret))}

def token_counts(token,initial,final,o):
    if token.shape!=(192,) or not np.issubdtype(token.dtype,np.integer) or not np.all((token>=0)&(token<248320)):
        raise ValueError('invalid final token IDs')
    k=cp.NCLASS[o[0]]
    assert np.array_equal(final,token==sp.CODES[np.arange(len(token))%k]), 'incorrect token/label assignment'
    legal=np.isin(token,sp.CODES[:k])
    return dict(n0=int(initial.sum()),correct=int((initial&final).sum()),
                wrong=int((initial&legal&~final).sum()),invalid=int((initial&~legal).sum()))

def route_data(model,old=False):
    def previous(name):
        return {(int(v['draw']),v['order'],v['method']):v for v in read(model/'analysis'/(name+'.csv'))}
    ort=previous('sensitivity_by_route') if old else None
    counts=previous('output_counts_by_route') if old else None
    aux={};out=[]
    for d in DRAW:
        for o in ORDERS:
            base={}
            for m in METHODS:
                key=(d,o,m);src=model/'scores'/filename(*key)
                with np.load(src,allow_pickle=False) as z:
                    for field in ('before_centroid',) if old else ('before_centroid','before_orth'):
                        if not np.array_equal(base.setdefault(field,z[field]),z[field]):
                            raise ValueError(f'Initial {field} differs between conditions in {src}')
                    row=auxiliary(z,'centroid')
                    for k in ('ridge_same','ridge_rms_shift'):
                        if z[k].shape!=(3,192) or not np.isfinite(z[k]).all():
                            raise ValueError(f'Invalid {k} in {src}')
                        row[k]=float(z[k].mean())*(100 if k=='ridge_same' else 1)
                    initial=z['full0'].astype(bool);final=z['full1'].astype(bool)
                    if old:
                        row.update({k:float(ort[key][k]) for k in ORTH})
                        count={k:int(counts[key][k]) for k in TOK}
                        for k in AUX:
                            assert abs(float(ort[key][k])-row[k])<1.e-9
                    else:
                        row.update(auxiliary(z,'orth'))
                        count=token_counts(z['token'],initial,final,o)
                        if 'initial_token' in z:
                            ids=z['initial_token'];k=cp.NCLASS[o[0]]
                            assert np.array_equal(initial,ids==sp.CODES[np.arange(192)%k])
                            assert np.array_equal(base.setdefault('initial_token',ids),ids)
                        if 'logit' in z:
                            k=cp.NCLASS[o[0]]
                            v=sp.full_choice(z['token'],z['logit'],np.arange(192)%k,k)
                            assert np.array_equal(v[1],z['choice1'])
                        if 'new_logit' in z and 'new_token' in z:
                            for j,t in enumerate(o[1:]):
                                k=cp.NCLASS[t]
                                new=sp.full_choice(z['new_token'][j],z['new_logit'][j],np.arange(128)%k,k)
                                for values,name in zip(new,cp.NEW):
                                    assert np.array_equal(values,z[name][j]), (src,name,j)
                    assert initial.sum()==count['n0']==sum(count[k] for k in TOK[1:])
                    assert (initial&final).sum()==count['correct']
                    out.append(dict(method=m,draw=d,order=o,**count))
                    aux[key]=row
    return aux,out

def full(model,size):
    # The same 10,000 paired resamples and exact acquisition convolution are
    # used in each size; unchanged random seed, class weights, draw weights.
    with tempfile.TemporaryDirectory() as tmp:
        tables=cp.main(model/'scores',Path(tmp),reps=10000,seed=cp.SEED)
    use_reference=size=='0.8B' and (model/'analysis'/'sensitivity_by_route.csv').exists()
    aux,out=route_data(model,use_reference)
    for name in SIMPLE:
        for row in tables[name]:
            sub=[r for (d,o,m),r in aux.items() if row['method']==m and
                 d==row.get('draw',d) and o==row.get('order',o)]
            row.update({k:np.mean([r[k] for r in sub]) for k in AUX})
    tables['output_counts_by_route']=out
    tables['output_counts']=[dict(method=m,**{k:sum(row[k] for row in out if row['method']==m)
                                             for k in TOK}) for m in METHODS]
    pairs=[r for r in tables['contrasts'] if r['metric']=='ret']
    assert len(pairs)==10 and len(tables['acquisition'])==20
    for r in pairs:
        assert r['lo40']<=r['lo_adj']<=r['hi_adj']<=r['hi40']
        assert not r['improved40'] or r['improved']
        assert not r['worse40'] or r['worse']
    return tables

def merge(group,tables,info,nd):
    for name,rows in tables.items():
        for r in rows:
            n_draws=1 if 'draw' in r else nd
            n_paths=n_draws*(1 if 'order' in r else len(ORDERS))
            group[name].append(dict(**info,n_draws=n_draws,n_paths=n_paths,**r))

def default_old():
    for loc in (HERE/'m08',HERE.parent/'src'/'budget3',HERE.parent/'budget3',HERE/'m0.8'):
        if (loc/'scores').is_dir():return loc
    return HERE/'m08'

def main(root=HERE,old=None,dest=None,interim_only=False):
    dest=Path(dest) if dest else Path(root)/'analysis'
    if old is None:old=default_old()
    interim={k:[] for k in SIMPLE}
    finals={k:[] for k in ALL}
    status=[]
    for size in SIZES:
        info=set_depth(size)
        model=Path(old) if size=='0.8B' else Path(root)/('m'+size[:-1])
        scores=model/'scores'
        n=available(scores)
        draws=[d for d,v in enumerate(n) if v==len(ORDERS)*len(METHODS)]
        row=dict(**info,files=sum(n),draws=' '.join(map(str,draws)),ready=int(len(draws)==3),
                 checks='',matched='',largest_gap='',outer90='')
        status.append(row)
        print(size,'scored by draw',n,'complete draws',draws,flush=True)
        if not draws:continue
        desc=describe(scores,draws)
        merge(interim,desc,info,len(draws))
        if len(draws)<3 or interim_only:continue
        tables=full(model,size)
        for name in SIMPLE:
            lookup={(r['method'],r.get('draw'),r.get('order')):r for r in tables[name]}
            for r in desc[name]:
                v=lookup[r['method'],r.get('draw'),r.get('order')]
                assert all(np.isclose(x,v[k],atol=1e-9,rtol=0,equal_nan=True)
                           for k,x in r.items() if k not in ('draw','order','method'))
        acq=tables['acquisition']
        row['checks']=sum(r['equiv'] for r in acq)
        row['matched']=int(row['checks']==20)
        row['largest_gap']=max(abs(r['diff']) for r in acq)
        row['outer90']=max(abs(r[k]) for r in acq for k in ('lo90','hi90','exact_lo90','exact_hi90'))
        merge(finals,tables,info,3)
        print(size,'acquisition checks',row['checks'],'/20','retention',
              ', '.join(f"{r['method']} {r['ret']:.4f}" for r in tables['summary']),flush=True)
    write_group(dest/'interim',interim)
    write(dest/'interim','status',[{k:r[k] for k in ('size','depth','layers','files','draws','ready')} for r in status])
    if not interim_only:
        write_group(dest,finals)
        write(dest,'status',status)
    return status

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=HERE,help='directory holding m2, m4, m9')
    ap.add_argument('--old',type=Path,help='0.8B reference directory with scores/ and analysis/')
    ap.add_argument('--dest',type=Path,help='output (default ROOT/analysis)')
    ap.add_argument('--interim-only',action='store_true',help='descriptive summaries only')
    args=ap.parse_args()
    main(args.root,args.old,args.dest,args.interim_only)
