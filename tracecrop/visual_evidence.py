"""Answer-preference intervention hypotheses; no labels or training."""
import numpy as np
from PIL import Image,ImageFilter


def null_crop(image,kind,seed):
    image=image.convert("RGB")
    if kind=="blur":
        return image.filter(ImageFilter.GaussianBlur(radius=max(1,min(image.size)/8)))
    if kind!="shuffle":
        raise ValueError(kind)
    original=np.asarray(image)
    result=original.copy()
    h,w=original.shape[:2]
    bh,bw=h//4,w//4
    rng=np.random.default_rng(seed)
    if min(bh,bw)==0:
        result=original.reshape(-1,3)[rng.permutation(h*w)].reshape(h,w,3)
    else:
        blocks=original[:4*bh,:4*bw].reshape(4,bh,4,bw,3).transpose(0,2,1,3,4).reshape(16,bh,bw,3)
        shuffled=blocks[rng.permutation(16)].reshape(4,4,bh,bw,3).transpose(0,2,1,3,4).reshape(4*bh,4*bw,3)
        result[:4*bh,:4*bw]=shuffled
    return Image.fromarray(result)


def query_proposal(question_heads,null_heads,layers,top_heads=8):
    q,g=np.asarray(question_heads,dtype=np.float64),np.asarray(null_heads,dtype=np.float64)
    if q.shape!=g.shape or q.ndim!=4 or q.shape[0]!=len(layers) or not np.isfinite(q).all() or not np.isfinite(g).all():
        raise ValueError("Expected matching finite layer/head/grid arrays")
    if (q<0).any() or (g<0).any():
        raise ValueError("Attention must be nonnegative")
    q=q/np.maximum(q.sum(axis=(2,3),keepdims=True),1e-300)
    g=g/np.maximum(g.sum(axis=(2,3),keepdims=True),1e-300)
    contrast=np.maximum(q-g,0)
    head_scores=np.sqrt((contrast**2).sum(axis=(2,3)))
    selected=np.argsort(-head_scores,axis=1,kind="stable")[:,:min(top_heads,q.shape[1])]
    scores=np.take_along_axis(head_scores,selected,axis=1).mean(axis=1)
    best=int(np.argmax(scores))
    attention=contrast[best,selected[best]].mean(axis=0)
    return attention,{"layer":int(layers[best]),"head_ids":selected[best].tolist(),"layer_scores":scores.tolist(),
        "no_positive_signal":bool(scores[best]<=1e-12),"adaptation":"within-image normalization and preserved answer format; proposal-only port, not full LASER"}


def answer_key(answer):
    return " ".join(answer.casefold().split())


def choose_outputs(answers,loglikelihood,entropy,tolerance=1e-6):
    """LL[view, real/blur/shuffle, generated-answer index], including EOS.

    Log likelihood is per-token mean, so margins are normalized preference
    scores rather than literal sequence posterior odds. All controls share
    the same bank; returned values index the three generated answers.
    """
    ll=np.asarray(loglikelihood,dtype=np.float64)
    entropy=np.asarray(entropy,dtype=np.float64)
    if len(answers)!=3 or ll.shape!=(3,3,3) or entropy.shape!=(3,) or not np.isfinite(ll).all() or not np.isfinite(entropy).all():
        raise ValueError("Invalid evidence bank")
    keys=[answer_key(answer) for answer in answers]
    self_real=np.array([ll[i,0,i] for i in range(3)])
    gap=np.array([ll[i,0,i]-ll[i,1,i] for i in range(3)])
    single=np.zeros(3)
    robust=np.zeros(3)
    raw=np.zeros(3)
    for i in [1,2]:
        if not keys[i] or keys[i]==keys[0]:
            continue
        raw[i]=ll[i,0,i]-ll[i,0,0]
        blur=ll[i,1,i]-ll[i,1,0]
        shuffle=ll[i,2,i]-ll[i,2,0]
        single[i]=raw[i]-blur
        robust[i]=min(raw[i],raw[i]-blur,raw[i]-shuffle)
    def gated(values,indices=(0,1,2)):
        best=max(indices,key=lambda i:values[i])
        return best if values[best]>tolerance else 0
    outputs={"vicrop":0,"query_crop":1,"paired_crop":2,
        "confidence_select":int(np.argmax(self_real)),"entropy_select":int(np.argmin(entropy)),
        "evidence_gap":gated(gap),"single_null_margin":gated(single),
        "robust_single":gated(robust,(0,1)),"robust_evidence":gated(robust)}
    corroborated=bool(keys[1] and keys[1]==keys[2] and keys[1]!=keys[0])
    outputs["consensus_only"]=1 if corroborated else 0
    outputs["corroborated_evidence"]=outputs["robust_evidence"] if corroborated else 0
    return outputs,{"self_loglikelihood":self_real.tolist(),"first_token_entropy":entropy.tolist(),
        "self_evidence_gap":gap.tolist(),"raw_answer_margin":raw.tolist(),"single_null_margin":single.tolist(),
        "robust_margin":robust.tolist(),"tolerance":tolerance}
