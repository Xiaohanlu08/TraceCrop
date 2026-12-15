"""Run boundary probes without modifying the upstream baseline."""
import json
import sys
import warnings
from pathlib import Path
import numpy as np

sys.path.insert(0,sys.argv[1])
from utils import bbox_from_att_image_adaptive

results=[]
for size in [(1400,1000),(20,4000),(4000,20),(8,8),(100000,100)]:
    attention=np.ones((12,16),dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            box=bbox_from_att_image_adaptive(attention,size,224)
            valid=bool(0<=box[0]<box[2]<=size[0] and 0<=box[1]<box[3]<=size[1])
            result={"size":size,"bbox":box,"valid":valid}
        except Exception as error:
            result={"size":size,"error":repr(error)}
        result["warnings"]=sorted(set(str(w.message) for w in caught))
    results.append(result)
print(json.dumps(results,indent=2))
