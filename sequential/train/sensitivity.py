"""Additional pre-specified diagnostics; independent of the decision on the main probe."""
import score_probes as sp
from score_probes import np,ORDERS,METHODS,LAYERS,NC,HERE
import compare as cp
import itertools
def orthogonal(z,Q):
    x=z.astype('d')
    return x-(x@Q)@Q.T
def first_probes(data,axes,o):
    out=[]
    for l in LAYERS:
        W=np.vstack([axes['U'],axes['axes'][l-1,0],axes['axes'][l-1,1]])
        Q,R=np.linalg.qr(W.T)
        assert np.linalg.matrix_rank(R)==10
        X=orthogonal(data[f'fit{l}'],Q)
        pars=sp.fit(X,data['ty'],NC[o[0]])
        assert abs(pars[1]@Q).max()<1e-10
        init=sp.predict(orthogonal(data[f'test{l}'],Q),pars)[0]
        out.append((Q,pars,init))
    return out
