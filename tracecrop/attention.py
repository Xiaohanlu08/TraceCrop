"""Label-free fusion and fixed-geometry localization helpers."""
import numpy as np


def normalize_map(values):
    values=np.asarray(values,dtype=np.float64)
    if values.ndim!=2 or not np.isfinite(values).all():
        raise ValueError("Attention must be a finite 2D map")
    values=np.maximum(values,0)
    total=values.sum()
    if total<=0:
        return np.full_like(values,1/values.size)
    return values/total


def fuse_maps(maps,mode):
    values=np.stack([normalize_map(m) for m in maps])
    if mode=="mean":
        return normalize_map(values.mean(axis=0))
    if mode=="median":
        return normalize_map(np.median(values,axis=0))
    if mode=="entropy_select":
        entropy=-(values*np.log(np.maximum(values,1e-300))).sum(axis=(1,2))
        return values[int(np.argmin(entropy))]
    raise ValueError(mode)


def normalized_entropy(values):
    values=normalize_map(values)
    if values.size==1:
        return 0.0
    result=-(values*np.log(np.maximum(values,1e-300))).sum()/np.log(values.size)
    return float(np.clip(result,0,1))


def match_box_geometry(candidate,reference,image_size):
    width,height=int(reference[2]-reference[0]),int(reference[3]-reference[1])
    if width<=0 or height<=0:
        raise ValueError("Empty reference crop")
    x=int(round((candidate[0]+candidate[2]-width)/2))
    y=int(round((candidate[1]+candidate[3]-height)/2))
    x=max(0,min(x,image_size[0]-width))
    y=max(0,min(y,image_size[1]-height))
    return (x,y,x+width,y+height)
