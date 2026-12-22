"""Shared plumbing. See run.sh for the local CPU environment."""
from core24 import Base,choose,init,e,torch,F,np,Path,TRAIN,DEV,BUF,CAL,LAY,L,NCLASS,rms,inject,score,read,teacher_path,save,taskdata,layers,sample,json
import hashlib
P=Path(__file__).resolve().parent
ROOT=P.parent;BASE=P/'base';DEST=P/'results';EVAL=P/'evaldata';WEIGHTS=P/'models'
ORDERS=['SNQ','NQS','QSN']
for p in (BASE,DEST,EVAL,WEIGHTS):p.mkdir(exist_ok=True)
def block(m,x,pack,i):
    # Block 24 is terminal; evaluate its last eight positions for each sequence.
    if i!=23:return m.block(x,pack,i)
    return m.block(x,(*pack[:3],choose(pack).reshape(-1),pack[-1]),i)
def idxs(pack,i):
    if i!=23:return choose(pack)
    return torch.arange(len(pack[-1])*L).view(-1,L)
def items():
    return {t: [x for x,_ in sample.load()[t,'replication']] for t in 'SNQ'}
