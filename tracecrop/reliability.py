"""Label-free spatial agreement and soft visual-support hypotheses.

These are reliability heuristics, not calibrated correctness probabilities or
physical laws. Agreement can also reinforce a common incorrect region.
"""
import numpy as np
from PIL import Image
from .attention import normalize_map


def visual_support(image,shape):
    """Mean within-token gradient magnitude; no artificial image-edge border."""
    height,width=map(int,shape)
    if min(height,width)<=0:
        raise ValueError("Invalid visual grid")
    gray=np.asarray(image.convert("L").resize((width*28,height*28),Image.Resampling.BILINEAR),dtype=np.float64)/255
    gx=np.abs(np.diff(gray,axis=1,prepend=gray[:,:1]))
    gy=np.abs(np.diff(gray,axis=0,prepend=gray[:1,:]))
    energy=(gx+gy).reshape(height,28,width,28).mean(axis=(1,3))
    scale=float(np.quantile(energy,.95))
    return np.clip(energy/scale,0,1) if scale>0 else np.zeros_like(energy)


def agreement_fusion(maps,support=None,mode="consensus"):
    if mode not in ["mean","consensus"]:
        raise ValueError(mode)
    if not maps:
        raise ValueError("At least one layer is required")
    values=np.stack([normalize_map(m) for m in maps])
    if support is not None:
        support=np.asarray(support,dtype=np.float64)
        if support.shape!=values.shape[1:] or not np.isfinite(support).all() or (support<0).any() or (support>1).any():
            raise ValueError("Support must be a finite [0,1] map on the same grid")
        # Retain at least one quarter of any region's response: blank/low-edge
        # pixels are not universally irrelevant, especially in natural images.
        values=np.stack([normalize_map(m*(.25+.75*support)) for m in values])
    layers=len(values)
    distance=np.zeros((layers,layers),dtype=np.float64)
    for i in range(layers):
        for j in range(i):
            p,q=values[i],values[j]
            midpoint=(p+q)/2
            kl=lambda a:np.sum(a*np.log(np.maximum(a,1e-300)/np.maximum(midpoint,1e-300)))
            distance[i,j]=distance[j,i]=np.clip((kl(p)+kl(q))/(2*np.log(2)),0,1)
    positive=distance[np.triu_indices(layers,1)]
    positive=positive[positive>1e-12]
    temperature=float(np.median(positive)) if len(positive) else 1.0
    affinity=np.exp(-distance/temperature)
    density=(affinity.sum(axis=1)-1)/(layers-1) if layers>1 else np.ones(1)
    weights=density/density.sum() if mode=="consensus" else np.full(layers,1/layers)
    fused=normalize_map(np.einsum("l,lhw->hw",weights,values))
    return fused,{"weights":weights.tolist(),"pairwise_js_distance":distance.tolist(),
        "kernel_temperature":temperature,"soft_support_floor":.25 if support is not None else None,
        "interpretation":"agreement weights, not correctness probabilities"}
