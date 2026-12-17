"""Untrained three-stage guidance operators; not yet wired into a VLM decoder.

Prompt-persistent attention is a nuisance proxy, not a background annotation.
Graph propagation has no learned parameters. None of these invariants establish
grounding quality, causal identification, or improved answer accuracy.
"""
import numpy as np


def distribution(values):
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=1 or not x.size or not np.isfinite(x).all() or (x<0).any() or x.sum()<=0:
        raise ValueError('Expected finite nonnegative scores with positive mass')
    return x/x.sum()


def guidance(base_scores,generic_attention,text_attention,features,positions,*,
             suppress=True,text=True,graph=True,suppression=.4,text_mix=.5,
             restart=.5,neighbors=8,temperature=.2,spatial_scale=.3,
             max_steps=128,tolerance=1e-10,bias_clip=2.):
    """Compute a bounded visual-attention bias with one policy for every query.

    generic_attention: [neutral prompts,N]; text_attention: [question tokens,N].
    features: frozen model features [N,D], positions: original coordinates [N,2]
    in [0,1]. Caller must exclude template/special tokens and respect model masks.
    All constants are engineering defaults, not validated optimum parameters.
    """
    base=distribution(base_scores);n=len(base)
    generic=np.asarray(generic_attention,dtype=np.float64)
    query=np.asarray(text_attention,dtype=np.float64)
    z=np.asarray(features,dtype=np.float64);xy=np.asarray(positions,dtype=np.float64)
    if generic.ndim!=2 or query.ndim!=2 or generic.shape[1]!=n or query.shape[1]!=n or not len(generic) or not len(query):
        raise ValueError('Expected nonempty prompt/token maps aligned to visual tokens')
    for maps in [generic,query]:
        if not np.isfinite(maps).all() or (maps<0).any() or (maps.sum(axis=1)<=0).any():
            raise ValueError('Invalid attention maps')
    if z.ndim!=2 or z.shape[0]!=n or not z.shape[1] or xy.shape!=(n,2) or not np.isfinite(z).all() or not np.isfinite(xy).all() or (xy<0).any() or (xy>1).any():
        raise ValueError('Invalid frozen features or normalized coordinates')
    if not (0<=suppression<1 and 0<=text_mix<=1 and 0<=restart<1 and neighbors>=1 and temperature>0 and spatial_scale>0 and max_steps>=1 and tolerance>0 and bias_clip>=0):
        raise ValueError('Invalid guidance configuration')
    # A: attenuate consistently prominent neutral-prompt locations softly.
    common=(generic/generic.sum(axis=1,keepdims=True)).min(axis=0)
    nuisance=common/max(float(common.max()),1e-12)
    retention=1-suppression*nuisance if suppress else np.ones(n)
    # B: use the model's own text-to-visual attention, no new cross-modal MLP.
    text_seed=(query/query.sum(axis=1,keepdims=True)).mean(axis=0)
    mixed=(1-text_mix)*base+text_mix*text_seed if text else base
    seed=distribution(retention*mixed)
    transition=None;steps=0;residual=0.
    if graph:
        norm=np.linalg.norm(z,axis=1,keepdims=True)
        unit=z/np.maximum(norm,1e-12)
        cosine=np.clip(unit@unit.T,-1,1)
        distance=((xy[:,None,:]-xy[None,:,:])**2).sum(axis=-1)
        weights=np.exp((cosine-1)/temperature-distance/(2*spatial_scale**2))
        np.fill_diagonal(weights,1.)
        k=min(int(neighbors),n)
        selected=np.argsort(-weights,axis=1,kind='stable')[:,:k]
        sparse=np.zeros_like(weights)
        np.put_along_axis(sparse,selected,np.take_along_axis(weights,selected,axis=1),axis=1)
        weights=np.maximum(sparse,sparse.T)*np.sqrt(retention[:,None]*retention[None,:])
        transition=weights/weights.sum(axis=1,keepdims=True)
        result=seed.copy()
        for steps in range(1,max_steps+1):
            updated=(1-restart)*seed+restart*(transition.T@result)
            change=np.abs(updated-result).sum();result=updated
            if change<=tolerance: break
        residual=float(np.abs((1-restart)*seed+restart*(transition.T@result)-result).sum())
    else:
        result=seed
    bias=np.clip(np.log(np.maximum(result,1e-12))-np.log(np.maximum(base,1e-12)),-bias_clip,bias_clip)
    return {'distribution':result,'visual_bias':bias,'retention':retention,'text_seed':text_seed,
        'transition':transition,'steps':steps,'fixed_point_residual_l1':residual,
        'fixed_point_error_bound_l1':residual/(1-restart),
        'scope':'CPU operator prototype; no VLM integration or accuracy result'}


def redistribute_visual_attention(probabilities,visual_indices,bias):
    """Post-softmax reference operator: preserve visual mass and causal zeros.

    Caller must apply the result before attention@V to affect actual inference.
    A detached map/plot passed through this function does not change a model.
    """
    p=np.asarray(probabilities,dtype=np.float64)
    indices=np.asarray(visual_indices)
    b=np.asarray(bias,dtype=np.float64)
    if p.ndim<1 or not np.isfinite(p).all() or (p<0).any() or indices.ndim!=1 or indices.dtype.kind not in 'iu' or not len(indices) or len(set(indices.tolist()))!=len(indices) or indices.min()<0 or indices.max()>=p.shape[-1] or b.shape!=indices.shape or not np.isfinite(b).all():
        raise ValueError('Invalid attention, indices or bias')
    old=p[...,indices];mass=old.sum(axis=-1,keepdims=True)
    # Row-specific stabilization uses only positions that were already allowed.
    logits=np.full(old.shape,-np.inf,dtype=np.float64)
    np.log(old,out=logits,where=old>0)
    logits=logits+b
    peak=np.max(logits,axis=-1,keepdims=True)
    peak=np.where(np.isfinite(peak),peak,0.)
    changed=np.exp(logits-peak)
    total=changed.sum(axis=-1,keepdims=True)
    changed=np.divide(changed,total,out=np.zeros_like(changed),where=total>0)*mass
    result=p.copy();result[...,indices]=changed
    return result
