"""Alternative decoder with dense updated weights. Checks outputs and independent probes."""
from pathlib import Path
import numpy as np,json
import torch
import engine as e
import decode_cached as d
from safetensors.torch import load_file
import score_probes as sp
P=Path(__file__).resolve().parent
def forward(m,E,G,Q,lines):
    ids,rope,groups,extra,tail,last,sel,path,valid,lens=d._pack(lines,1,False)
    x=E[ids];out={}
    for i in range(24):
        layer=e.loadlayer(i)
        if i<23:layer[e.D].addmm_(Q[i].float(),m['coef'][i])
        else:layer[e.D].add_(m['last'])
        get=layer.__getitem__
        a=d._norm(x,get('input_layernorm.weight'))
        if (i+1)%4==0:y,_=d._full(a,get,rope,groups,extra)
        else:y,_=d._linear(a,get,groups,extra,tail,last)
        y.add_(x)
        x=d._mlp(y[sel] if i==23 else y,get)
        if i+1 in sp.LAYERS:out[i+1]=x[sel].numpy().copy()
        del a,y,layer,get
    z=d._norm(x,G)@E.T
    return out,z.argmax(1).numpy(),z[:,sp.CODES.tolist()].numpy()
@torch.inference_mode()
def main():
    e.init()
    import sample
    rows=sample.inputs()
    axes=np.load(P/'base/axes.npz')
    Q=[torch.linalg.qr(torch.from_numpy(np.vstack((axes['U'],*ax))).double().T).Q for ax in axes['axes']]
    E=e.readkey(e.E);G=e.readkey(e.G)
    checks=[];sel=[0,21,42,63,100,121,142,163]
    import sys
    method_list=sys.argv[1] if len(sys.argv)>1 else 'FG'
    n=int(sys.argv[2]) if len(sys.argv)>2 else 3
    for draw in range(n):
      for order in sp.ORDERS:
        t=order[0];k=sp.NC[t]
        lines=[rows[t]['replication'][i] for i in sel]
        with np.load(P/'evaldata'/f'd{draw}_{t}.npz') as sample:
            params=sp.initial(sample,k)[1]
        for m in method_list:
            name=f'd{draw}_{order}_{m}'
            state=load_file(str(P/'models'/f'{name}.safetensors'))
            out,toks,code=forward(state,E,G,Q,lines)
            with np.load(P/'results'/f'{name}.npz') as z:
                Y=z['token'][sel]; C=z['logit'][sel,:k].argmax(1)
                entry=dict(path=name,ids=sel,token=toks.tolist(),expected=Y.tolist(),
                    choice=code[:,:k].argmax(1).tolist(),expected_choice=C.tolist(),probes=[])
                for j,l in enumerate(sp.LAYERS):
                    a=z[f'h{l}'][sel].astype('d');b=out[l].astype('d')
                    def clf(x):
                        mu,B,_=params[j]
                        x=x/np.sqrt((x*x).mean(1,keepdims=True)+1.e-6)
                        return ((x-mu)@B.T).argmax(1).tolist()
                    entry['probes'].append(dict(layer=l,actual=clf(b),expected=clf(a),rel_error=float(np.linalg.norm(a-b)/np.linalg.norm(a))))
            e.log(name,'merged matches',int((Y==toks).sum()),sum(a==b for w in entry['probes'] for a,b in zip(w['actual'],w['expected'])))
            checks.append(entry)
    assert all(r['token']==r['expected'] for r in checks)
    assert all(r['choice']==r['expected_choice'] for r in checks)
    assert all(k['actual']==k['expected'] for r in checks for k in r['probes'])
    (P/'semantic_stats').mkdir(exist_ok=True)
    (P/'semantic_stats'/'merged.json').write_text(json.dumps(checks,indent=1))
if __name__=='__main__':main()
