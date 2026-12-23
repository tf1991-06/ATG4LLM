"""Additional v1.3 F checkpoint measurement on the same unseen first-task panel."""
from forward import *
if __name__=='__main__':
 init()
 with torch.inference_mode():
  m=Stream();ax=axes(m)
  for d in range(3):
   for o in ORDERS:
    capture(m,ax,'verify',d,o,'F')
