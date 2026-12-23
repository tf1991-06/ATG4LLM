"""Independent, post-training evaluation with frozen linear and centroid probes.

    python score_probes.py
    python score_probes.py --draw 0 --order SNQ --method D
    python score_probes.py --initial-only    # read only, no output files

The evaluator opens no model, teacher, protection buffer, or training code.
Fit labels and embeddings are from 128 held-out examples at acquisition. Test
labels are used solely for scoring 192 different examples at both snapshots.
No fit is performed on final embeddings, including normalization or centering.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ORDERS = ('SNQ','NQS','QSN')
METHODS = 'ABCDE'
NC = {'S':2, 'N':4, 'Q':4}
CODES = np.array([357,417,351,414])
LAYERS = (8,16,23)
N_FIT, N_TEST, DIM = 128, 192, 1024


def checked(x, shape, key):
    x = np.asarray(x)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f'Invalid {key}, expected finite {shape}, got {x.shape}')
    return x


def normalized(h, n):
    v = checked(h, (n,DIM), 'hidden').astype(np.float64)
    return v / np.sqrt((v*v).mean(axis=1,keepdims=True) + 1.e-6)


def fit(h, ty, k):
    """Ridge penalty 0.1 times mean kernel diagonal. No test information."""
    if not np.array_equal(ty, np.arange(N_FIT)%k):
        raise ValueError('Unexpected probe fit labels')
    x = normalized(h,N_FIT)
    mu = x.mean(axis=0)
    x -= mu
    gram = x @ x.T
    ridge = .1 * np.trace(gram)/N_FIT
    if not ridge > 0:
        raise ValueError('Degenerate design')
    gram.flat[::N_FIT+1] += ridge
    target = np.eye(k)[ty] - 1./k
    w = np.linalg.solve(gram,target).T @ x
    centers = np.stack([x[ty==j].mean(axis=0) for j in range(k)])
    return mu, w, centers


def predict(h, params):
    """Centroid scores omit the common -||x||^2 term."""
    mu, w, centers = params
    x = normalized(h,N_TEST) - mu
    return x @ w.T, 2*(x@centers.T) - np.sum(centers**2,axis=1)


def full_choice(token, logit, y, k):
    token = checked(token,(len(y),),'token')
    logit = checked(logit,(len(y),4),'logit')
    if not np.all((token>=0) & (token<248320)):
        raise ValueError('Invalid full vocabulary token')
    return token==CODES[y], logit[:,:k].argmax(axis=-1)==y


def initial(z, k):
    """Fit each probe exactly once for the shared first-task snapshot."""
    y = z['y']
    if not np.array_equal(y, np.arange(N_TEST)%k):
        raise ValueError('Unexpected test labels or ordering')
    params = [fit(z[f'fit{l}'],z['ty'],k) for l in LAYERS]
    scores = np.stack([predict(z[f'test{l}'],p) for l,p in zip(LAYERS,params)], axis=1)
    f,c = full_choice(z['token'], z['logit'], y, k)
    return y, params, scores, f, c


def score(z, first, order):
    """Scores have axes (probe type, layer, test example, class)."""
    y, params, start, f0, c0 = first
    finish = np.stack([predict(z[f'h{l}'],p) for l,p in zip(LAYERS,params)], axis=1)
    f1,c1 = full_choice(z['token'],z['logit'],y,NC[order[0]])
    new_token = checked(z['new_token'],(2,N_FIT),'new_token')
    new_logit = checked(z['new_logit'],(2,N_FIT,4),'new_logit')
    new = [full_choice(new_token[i],new_logit[i],np.arange(N_FIT)%NC[t],NC[t])
           for i,t in enumerate(order[1:])]
    before, before_centroid = start.argmax(axis=-1) == y
    after, after_centroid = finish.argmax(axis=-1) == y
    new_full,new_choice = np.stack(new,axis=1)
    return dict(new_full=new_full,new_choice=new_choice,
                before=before,after=after,before_centroid=before_centroid,
                after_centroid=after_centroid,full0=f0,full1=f1,choice0=c0,choice1=c1,
                ridge_rms_shift=np.sqrt(np.mean((finish[0]-start[0])**2,axis=-1)),
                ridge_same=start[0].argmax(axis=-1)==finish[0].argmax(axis=-1))


def main(root=HERE, draws=range(3), orders=ORDERS, methods=METHODS, initial_only=False):
    root = Path(root)
    for d in draws:
        for o in orders:
            with np.load(root/'evaldata'/f'd{d}_{o[0]}.npz',allow_pickle=False) as z:
                first = initial(z,NC[o[0]])
            if initial_only:
                base = 100*(first[2].argmax(axis=-1)==first[0]).mean(axis=-1)
                print(d,o,'initial % ridge, centroid',base.round(3).tolist())
                continue
            for m in methods:
                name = f'd{d}_{o}_{m}.npz'
                with np.load(root/'results'/name,allow_pickle=False) as z:
                    observed = score(z,first,o)
                dest = root/'scores'
                dest.mkdir(exist_ok=True)
                np.savez_compressed(dest/name,**observed)
                print(name, 'ridge %', *(round(100*observed[k].mean(),4) for k in ('before','after')))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=HERE)
    ap.add_argument('--draw',type=int,choices=range(3))
    ap.add_argument('--order',choices=ORDERS)
    ap.add_argument('--method',choices=tuple(METHODS))
    ap.add_argument('--initial-only',action='store_true')
    args=ap.parse_args()
    main(args.root,range(3) if args.draw is None else (args.draw,),
         ORDERS if args.order is None else (args.order,),
         METHODS if args.method is None else (args.method,),args.initial_only)
