"""Development hypothesis: question contrast, regional consensus and stability.

Scores are heuristic rankings, not correctness probabilities or physical laws.
All selectors share the same candidate boxes and the V4 crop geometry.
"""
import numpy as np
from .attention import normalize_map,match_box_geometry


def midranks(values):
    _,inverse,counts=np.unique(values,return_inverse=True,return_counts=True)
    return ((np.cumsum(counts)-counts/2)/len(values))[inverse]


def select_region(question_maps,general_maps,image_size,reference,layers,mode):
    if mode not in ["region22","region7","stable22","multiconstraint"]:
        raise ValueError(mode)
    if 22 not in layers or len(layers)!=len(set(layers)):
        raise ValueError("Unique layers must include22")
    q=np.stack([normalize_map(question_maps[layer]) for layer in layers])
    g=np.stack([normalize_map(general_maps[layer]) for layer in layers])
    if q.shape!=g.shape:
        raise ValueError("Question/general grids differ")
    _,height,width=q.shape
    iw,ih=map(int,image_size)
    rw,rh=reference[2]-reference[0],reference[3]-reference[1]
    if not (0<=reference[0]<reference[2]<=iw and 0<=reference[1]<reference[3]<=ih):
        raise ValueError("Reference outside image")
    candidates=[tuple(reference)]
    for y in range(height):
        for x in range(width):
            cx,cy=(x+.5)*iw/width,(y+.5)*ih/height
            candidates.append(match_box_geometry((cx,cy,cx,cy),reference,image_size))
    candidates=list(dict.fromkeys(candidates))
    boxes=np.asarray(candidates,dtype=np.float64)
    def lift(current):
        # Exact fractional overlap with the model's spatial cells; do not
        # round a small high-resolution crop up to an entire attention cell.
        x0=np.arange(width)*iw/width
        y0=np.arange(height)*ih/height
        fx=np.maximum(0,np.minimum(current[:,2,None],x0+iw/width)-np.maximum(current[:,0,None],x0))/(iw/width)
        fy=np.maximum(0,np.minimum(current[:,3,None],y0+ih/height)-np.maximum(current[:,1,None],y0))/(ih/height)
        weights=fy[:,:,None]*fx[:,None,:]
        qm=np.einsum("bhw,lhw->lb",weights,q)
        gm=np.einsum("bhw,lhw->lb",weights,g)
        area=(rw*rh)/(iw*ih)
        return np.log((qm+1e-8*area)/(gm+1e-8*area))
    center=lift(boxes)
    offsets=[(0,0),(-iw/width/2,0),(iw/width/2,0),(0,-ih/height/2),(0,ih/height/2)]
    shifted=[]
    for dx,dy in offsets:
        current=boxes.copy()
        current[:,0]=np.clip(current[:,0]+dx,0,iw-rw)
        current[:,1]=np.clip(current[:,1]+dy,0,ih-rh)
        current[:,2]=current[:,0]+rw
        current[:,3]=current[:,1]+rh
        shifted.append(lift(current))
    worst=np.min(shifted,axis=0)
    center_ranks=np.stack([midranks(values) for values in center])
    worst_ranks=np.stack([midranks(values) for values in worst])
    indices=[layers.index(22)] if mode in ["region22","stable22"] else list(range(len(layers)))
    relevance=np.median(center_ranks[indices],axis=0)
    stability=np.median(worst_ranks[indices],axis=0)
    score=(relevance+stability)/2 if mode in ["stable22","multiconstraint"] else relevance
    selected=int(np.argmax(score))
    return candidates[selected],{"mode":mode,"layers":[layers[i] for i in indices],"selected_index":selected,
        "candidate_count":len(candidates),"selected_score":float(score[selected]),
        "selected_log_lift":[float(center[i,selected]) for i in indices],
        "selected_worst_jitter_log_lift":[float(worst[i,selected]) for i in indices],
        "changed_from_v4":selected!=0,"interpretation":"regional ranking and finite-jitter robustness, not calibrated reliability"},
