from __future__ import annotations
import numpy as np
def metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float); sse=float(((y-p)**2).sum()); sst=float(((y-y.mean())**2).sum()); return {'mae':float(np.abs(y-p).mean()),'rmse':float(np.sqrt(np.mean((y-p)**2))),'r2':float(1-sse/sst) if sst else None}
