"""Same math and same tensors as semantic_fit, with one base layer in memory at a time."""
from semantic_fit import *
from core24 import codes
class OnDemand:
    def __getitem__(self,i):return e.loadlayer(i)
class Stream(Base):
    def __init__(self):
        self.embed=e.readkey(e.E);self.g=e.readkey(e.G)
        self.u=(self.embed[codes]*(1+self.g)).double()
        self.a=torch.linalg.solve(self.u@self.u.T,self.u).T.contiguous()
        self.ws=OnDemand()
        assert (self.u@self.a-torch.eye(4)).abs().max()<1e-10
        self.data=sample.load()
        e.log("layer-streaming")
def run():
    init()
    with torch.inference_mode():
        m=Stream();ax=axes(m);ts=items()
        for d in (list(map(int,sys.argv[1].split(','))) if len(sys.argv)>1 else range(3)):
            for o in (sys.argv[2].split(',') if len(sys.argv)>2 else ORDERS):
                if not (BASE/f'd{d}_{o[0]}_F.npy').exists():seed(m,ax,d,o[0])
                for arm in (sys.argv[3] if len(sys.argv)>3 else 'FG'):
                    assert arm in METHODS
                    fit(m,ax,d,o,arm,ts,keep='--keep' in sys.argv)
                    gc.collect()
if __name__=='__main__':run()
