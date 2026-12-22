"""Compare merged parameter changes without loading the Qwen base model. NumPy only."""
from pathlib import Path
import json,struct, numpy as np
import compare as cp
P=Path(__file__).resolve().parent
def factors(file):
    with file.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        h=json.loads(f.read(n))
    out=[]
    for key,shape in [('coef',(23,10,3584)),('last',(1024,3584))]:
        ref=h[key]; assert ref['dtype']=='F32' and tuple(ref['shape'])==shape
        offset=ref['data_offsets'][0]
        out.append(np.memmap(file,dtype='<f4',mode='r',offset=8+n+offset,shape=shape))
    return out
def main():
    out=[];summary=[]
    for d in range(3):
        for o in cp.ORDERS:
            a,b=factors(P/'models'/f'd{d}_{o}_F.safetensors')
            c,e=factors(P/'models'/f'd{d}_{o}_G.safetensors')
            ds=[]
            for j in range(24):
                x,y=[v.astype('d',copy=True).ravel() for v in ((a[j],c[j]) if j<23 else (b,e))]
                r=x-y
                ds.append([x@x,y@y,x@y,r@r])
                out.append(dict(draw=d,order=o,layer=j+1,norm_F=np.linalg.norm(x),norm_G=np.linalg.norm(y),norm_F_minus_G=np.linalg.norm(r)))
            p,q,w,s=np.sum(ds,0)
            with np.load(P/'results'/f'd{d}_{o}_F.npz') as aa,np.load(P/'results'/f'd{d}_{o}_G.npz') as bb:
                k=cp.NCLASS[o[0]]
                summary.append(dict(draw=d,order=o,cosine=w/np.sqrt(p*q),relative_percent=100*np.sqrt(s/p),
                       differing_layers=sum(t[-1]>0 for t in ds),different_tokens=(aa['token']!=bb['token']).sum(),
                       different_choices=(aa['logit'][:,:k].argmax(1)!=bb['logit'][:,:k].argmax(1)).sum()))
    cp.save(P/'semantic_stats'/'weight_diff.csv',summary)
    cp.save(P/'semantic_stats'/'weight_diff_layers.csv',out)
if __name__=='__main__':main()
