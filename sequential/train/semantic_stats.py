"""Analysis of three-value sequential learning. No model or training code is imported.

python semantic_stats.py                 # all results, all three training draws
python semantic_stats.py --d0            # descriptive check with first draw only
python semantic_stats.py --with-h          # secondary two-margin condition H
python semantic_stats.py --packed        # resample just the small per-item archive
The first-task classifiers are fitted once per draw/order, and frozen. The labels
of the 192 other test items are only used for scoring. Absolute rates are percentages.
"""
import argparse
from pathlib import Path
from itertools import product
import compare as cp
import score_probes as sp
import sensitivity as sen
import numpy as np

HERE = Path(__file__).resolve().parent
ORDERS = cp.ORDERS
METHODS = 'ABCDEFG'
PRIMARY = ('FG','FC','FD','FE')
PAIRS = PRIMARY + ('FA','FB','GA','GB','GC','GD','GE') + cp.PAIRS
assert len(PAIRS)==21 and len(set(map(frozenset, PAIRS)))==21
EXTRAS = ('before_centroid','after_centroid','ret_centroid',
          'before_orth','after_orth','ret_orth','same','rms_shift','ret_invalid','ret_wrong')
FIELDS = cp.FIELDS + EXTRAS
IND = {key: i for i,key in enumerate(FIELDS)}
CATEGORIES = ('correct','wrong','invalid')
SCORES = tuple(cp.SHAPES)+('before_centroid','after_centroid','before_orth','after_orth',
                           'ridge_same','ridge_rms_shift','token','choice','initial_token','initial_choice')
FIRST = ('before','before_centroid','before_orth','full0','choice0','initial_token','initial_choice')


def evaluate(root, path, nd):
    """Portable archive includes predicted tokens and correctness, never old training targets."""
    path.mkdir(exist_ok=True, parents=True)
    with np.load(root/'base/axes.npz',allow_pickle=False) as z:
        axes = dict(z)
    for o,d in product(ORDERS,range(nd)):
        k = sp.NC[o[0]]
        with np.load(root/'evaldata'/f'd{d}_{o[0]}.npz',allow_pickle=False) as raw:
            base = dict(raw)
        original = sp.initial(base,k)
        ref = sen.first_probes(base,axes,o)
        pack = []
        for method in METHODS:
            name = f'd{d}_{o}_{method}.npz'
            with np.load(root/'results'/name,allow_pickle=False) as z:
                result = sp.score(z,original,o)
                a,b = [],[]
                for layer,(Q,params,init) in zip(sp.LAYERS,ref):
                    val = sp.predict(sen.orthogonal(z[f'h{layer}'],Q),params)[0]
                    a.append(init.argmax(1)==base['y'])
                    b.append(val.argmax(1)==base['y'])
                result.update(before_orth=np.stack(a),after_orth=np.stack(b),
                              token=z['token'],choice=z['logit'][:,:k].argmax(1),
                              initial_token=base['token'],initial_choice=base['logit'][:,:k].argmax(1))
            pack.append(result)
        np.savez_compressed(path/f'd{d}_{o}.npz',methods=METHODS,
                            **{key:np.stack([r[key] for r in pack]) for key in SCORES})


def checked(path,d,o):
    src = path/f'd{d}_{o}.npz'
    with np.load(src,allow_pickle=False) as z:
        assert z['methods'].item()==METHODS
        x={key:z[key] for key in SCORES}
    for key in SCORES:
        shape = cp.SHAPES.get(key,(192,) if 'token' in key or 'choice' in key else (3,192))
        if x[key].shape != (len(METHODS),)+shape or not np.isfinite(x[key]).all():
            raise ValueError(f'Invalid shape or values for {src} {key}')
        if key in FIRST and not (x[key]==x[key][0]).all():
            raise ValueError(f'Unmatched initial checkpoint for {src} {key}')
    k = sp.NC[o[0]]
    y = np.arange(192)%k
    valid = np.isin(x['token'],sp.CODES[:k])
    for pre,suf in [('initial_','0'),('','1')]:
        assert np.array_equal(x['full'+suf],x[pre+'token']==sp.CODES[y])
        assert np.array_equal(x['choice'+suf],x[pre+'choice']==y)
    x['invalid'] = ~valid
    x['wrong'] = valid & ~x['full1']
    x['kind'] = np.where(x['full1'],0,np.where(valid,1,2))
    x['eligible'] = x['full0'][0]
    return x


def expanded(x,order,old_w,new_w):
    # All methods use the same old/new item weights, including across draws and layers.
    v = cp.path_estimates(x,order,old_w,new_w)
    def sums(a):
        return (old_w @ a.reshape(-1,192).T).reshape(len(old_w),*a.shape[:-1])
    vals = []
    for probe in ('centroid','orth'):
        a,b = x['before_'+probe],x['after_'+probe]
        hit = sums(a)
        with np.errstate(invalid='ignore',divide='ignore'):
            for z in (hit/192,sums(b)/192,sums(a&b)/hit):
                vals.append(z.mean(-1)*100)
    vals.append(100*sums(x['ridge_same']).mean(-1)/192)
    vals.append(sums(x['ridge_rms_shift']).mean(-1)/192)
    with np.errstate(invalid='ignore',divide='ignore'):
        for what in ('invalid','wrong'):
            vals.append(100*sums(x[what]&x['full0'])/sums(x['full0']))
    return np.concatenate([v,np.stack(vals,-1)],axis=-1)


def evaluate_results(src,dest,nd,B,seed):
    nm = len(METHODS)
    rng = np.random.default_rng(seed)
    block = np.vstack((np.ones(nd),rng.multinomial(nd,np.full(nd,1/nd),B)))
    labels = {t:np.arange(128)%k for t,k in sp.NC.items()}
    nw = {t:cp.weights(y,B,rng) for t,y in labels.items()}
    new = {mode:{t:np.zeros((nd,nm,128),np.int64) for t in labels} for mode in cp.NEW}
    vals = np.empty((3,nd,nm,len(FIELDS)))
    pooled = np.zeros((B+1,nm,len(FIELDS)))
    tabs={k:[] for k in ('summary','by_order','by_draw','by_route','acquisition','contrasts',
                          'discordant','output_counts','output_counts_by_route','transitions',
                          'changed_output','leave_one','acquisition_detail')}
    routes=[]
    detailed=[]
    for oi,o in enumerate(ORDERS):
        old_w = cp.weights(np.arange(192)%sp.NC[o[0]],B,rng)
        for d in range(nd):
            x = checked(src,d,o)
            routes.append(x)
            v = expanded(x,o,old_w,nw)
            vals[oi,d]=v[0]
            w=block[:,d,None,None]
            pooled+=np.multiply(v,w,out=np.zeros_like(v),where=w>0)
            del v
            for a,t in enumerate(o[1:]):
                for mode in cp.NEW:
                    new[mode][t][d]+=x[mode][:,a]
                for j,m in enumerate(METHODS):
                    detailed.append(dict(method=m,draw=d,order=o,stage=a+2,task=t,
                                         **{k:100*x[k][j,a].mean() for k in cp.NEW}))
            mask=x['eligible']
            for j,m in enumerate(METHODS):
                n=np.bincount(x['kind'][j,mask],minlength=3)
                tabs['output_counts_by_route'].append(dict(method=m,draw=d,order=o,n0=mask.sum(),
                   **dict(zip(CATEGORIES,n)),invalid_but_choice_correct=(mask&x['invalid'][j]&x['choice1'][j]).sum()))
            for m,r in (pa for pa in PAIRS if pa[0]=='F'):
                i,j = METHODS.index(m),METHODS.index(r)
                diff=(x['kind'][i]!=x['kind'][j]) | (x['token'][i]!=x['token'][j]) | (x['choice'][i]!=x['choice'][j])
                for a in np.flatnonzero(mask&diff):
                    tabs['changed_output'].append(dict(method=m,ref=r,draw=d,order=o,item=a,
                          y=a%sp.NC[o[0]],initial_token=x['initial_token'][i,a],
                          m_token=x['token'][i,a],r_token=x['token'][j,a],
                          m_choice=x['choice'][i,a],r_choice=x['choice'][j,a],
                          m_type=CATEGORIES[x['kind'][i,a]],r_type=CATEGORIES[x['kind'][j,a]]))
    pooled /= len(routes)
    np.testing.assert_allclose(pooled[0],vals.mean((0,1)),rtol=0,atol=1e-11)
    for i,m in enumerate(METHODS):
        def add(tab,v,**keys):
            tabs[tab].append(dict(method=m,**keys,**dict(zip(FIELDS,v))))
        add('summary',pooled[0,i])
        for d in range(nd):add('by_draw',vals[:,d,i].mean(0),draw=d)
        for oi,o in enumerate(ORDERS):
            add('by_order',vals[oi,:,i].mean(0),order=o)
            for d in range(nd):add('by_route',vals[oi,d,i],draw=d,order=o)
        a = [r for r in tabs['output_counts_by_route'] if r['method']==m]
        cnt = {k:sum(v[k] for v in a) for k in ('n0',*CATEGORIES,'invalid_but_choice_correct')}
        assert cnt['n0']==sum(cnt[k] for k in CATEGORIES)
        assert abs(sum(pooled[0,i,IND[k]] for k in ('ret_full','ret_invalid','ret_wrong'))-100)<1e-9
        tabs['output_counts'].append(dict(method=m,**cnt))
        for task,stage in product(('all',*labels), (0,2,3)):
            rows=[r for r in detailed if r['method']==m and (task=='all' or task==r['task']) and stage in (0,r['stage'])]
            tabs['acquisition_detail'].append(dict(method=m,task=task,stage=stage,n_paths=len(rows),
                                **{k:np.mean([r[k] for r in rows]) for k in cp.NEW}))
    n=3*nd*2*128
    for m,r in PAIRS:
        i,j=METHODS.index(m),METHODS.index(r)
        for mode in cp.NEW:
            delta={t:z[:,i]-z[:,j] for t,z in new[mode].items()}
            pmf=cp.exact(delta,labels,n)
            l,h=100*(np.searchsorted(np.cumsum(pmf)+1e-12,[.05,.95])-n)/n
            k=IND[mode]
            diff=pooled[:,i,k]-pooled[:,j,k]
            lo,hi=cp.limits(diff[1:],.90)
            assert abs(diff[0]-100*sum(a.sum() for a in delta.values())/n)<1e-9
            tabs['acquisition'].append(dict(method=m,ref=r,metric=mode,level=pooled[0,i,k],
                baseline=pooled[0,j,k],diff=diff[0],lo90=lo,hi90=hi,exact_lo90=l,exact_hi90=h,
                equiv=int(min(lo,l)>=-1-1e-12 and max(hi,h)<=1+1e-12)))
        for metric,pre,end in (('ret','before','after'),('ret_full','full0','full1'),
                               ('ret_choice','choice0','choice1'),('ret_orth','before_orth','after_orth')):
            u,v = (np.concatenate([x[end][t][x[pre][t]] for x in routes]) for t in (i,j))
            tabs['discordant'].append(dict(method=m,ref=r,metric=metric,eligible=len(u),
                  kept_both=(u&v).sum(),only_method=(u&~v).sum(),only_ref=(~u&v).sum(),lost_both=(~u&~v).sum()))
        ua,ub=(np.concatenate([x['kind'][t,x['eligible']] for x in routes]) for t in (i,j))
        for ia,ib in product(range(3),repeat=2):
            tabs['transitions'].append(dict(method=m,ref=r,method_result=CATEGORIES[ia],
                                             ref_result=CATEGORIES[ib],n=((ua==ia)&(ub==ib)).sum()))
    elig={m+r:all(x['equiv'] for x in tabs['acquisition'] if (x['method'],x['ref'])==(m,r)) for m,r in PAIRS}
    confidence = 1-.05/len(PRIMARY)
    for m,r in PAIRS:
        i,j=METHODS.index(m),METHODS.index(r)
        for k,field in enumerate(FIELDS):
            go = pooled[:,i,k]-pooled[:,j,k]
            lo,hi=cp.limits(go[1:],.95)
            low,high=cp.limits(go[1:],confidence)
            nv=np.isfinite(go[1:]).sum()
            point=(vals[:,:,i,k]-vals[:,:,j,k])*(-1 if field in ('ret_invalid','ret_wrong','rms_shift','drop') else 1)
            primary=(m+r in PRIMARY and field=='ret')
            valid=(primary and elig[m+r] and nv==B and nd==3 and B>=10000)
            tabs['contrasts'].append(dict(method=m,ref=r,metric=field,level=pooled[0,i,k],baseline=pooled[0,j,k],
                diff=go[0],lo95=lo,hi95=hi,lo_adj=low,hi_adj=high,n_valid=nv,
                wins=(point>1e-10).sum(),ties=(abs(point)<=1e-10).sum(),losses=(point< -1e-10).sum(),
                primary=int(primary),matched=int(elig[m+r]),improved=int(valid and low>1e-10),worse=int(valid and high< -1e-10)))
        if m=='F':
            bylayer=(vals[:,:,i]-vals[:,:,j])[:,:,[IND['ret'+str(l)] for l in sp.LAYERS]]
            for axis,levels in enumerate((ORDERS,range(nd),sp.LAYERS)):
                if len(levels)>1:
                    for code,val in enumerate(levels):
                        tabs['leave_one'].append(dict(method=m,ref=r,exclude=('order','draw','layer')[axis],
                                   value=val,diff=np.delete(bylayer,code,axis=axis).mean()))
    dest.mkdir(exist_ok=True,parents=True)
    for title,tab in tabs.items():
        if tab: cp.save(dest/(title+'.csv'),tab)
        elif title=='changed_output':
            (dest/'changed_output.csv').write_text('method,ref,draw,order,item,y,initial_token,m_token,r_token,m_choice,r_choice,m_type,r_type\n')
    main_acq=[x for x in tabs['acquisition'] if x['method']+x['ref'] in PRIMARY]
    lines=[f'Seed {seed}, {B} paired replicates, {nd} training draws, 3 fixed orders.',
           f"Acquisition within 1 pt for both forms of the paired 90% interval, primary {sum(z['equiv'] for z in main_acq)}/8, "
           f"all {sum(z['equiv'] for z in tabs['acquisition'])}/{len(tabs['acquisition'])}.",
           'Method minus reference, percentage points except RMS shift. Final retention among initially correct is averaged equally by layer and route.',
           'Only ret on FG, FC, FD, FE receives a primary comparison, with 98.75% Bonferroni limits and pair-specific acquisition gating.',
           'Other comparisons and secondary outcomes are exploratory. Counts include repeated items across draws and layers.',
           'The probe fits, labels, datasets and orders are treated as fixed. Items resampled by class, training draws as shared blocks.',
           'A higher value is favorable except drop, rms_shift, ret_invalid and ret_wrong. The latter two are conditional on initial full correctness.']
    if nd<3 or B<10000: lines.append('Partial run, descriptive only.')
    for q in tabs['summary']:lines.append(q['method']+' '+' '.join(f'{k}={q[k]:.4f}' for k in (*cp.NEW,'ret','after','ret_full','ret_choice')))
    for q in tabs['contrasts']:
        if q['primary']:lines.append('{method}-{ref} {diff:+.4f} [{lo_adj:+.4f}, {hi_adj:+.4f}], matched={matched}, wins/ties/losses={wins}/{ties}/{losses}'.format(**q))
    (dest/'comparison.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=HERE,help='study directory containing evaldata, results and base')
    ap.add_argument('--dest',type=Path)
    ap.add_argument('--reps',type=int,default=10000)
    ap.add_argument('--seed',type=int,default=cp.SEED)
    ap.add_argument('--draws',type=int,choices=[1,2,3],default=3)
    ap.add_argument('--d0',action='store_true')
    ap.add_argument('--with-h',action='store_true',help='include optional two-margin sensitivity condition H')
    ap.add_argument('--packed',action='store_true',help='read precomputed per-item scores under dest/paired')
    args=ap.parse_args()
    if args.reps<1:ap.error('reps must be positive')
    draws=1 if args.d0 else args.draws
    dest=args.dest or args.root/'semantic_stats'
    if not args.dest and draws<3:dest/= ('d0' if draws==1 else 'd01')
    src=dest/'paired'
    if args.packed:
        with np.load(src/'d0_SNQ.npz',allow_pickle=False) as z:
            args.with_h = args.with_h or z['methods'].item().endswith('H')
    if args.with_h:
        PAIRS += tuple(m+'H' for m in METHODS)
        METHODS += 'H'
    if not args.packed:evaluate(args.root,src,draws)
    evaluate_results(src,dest,draws,args.reps,args.seed)
