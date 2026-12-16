"""Development-only cross-view critics over the frozen V7 probability bank."""
import numpy as np
from .visual_evidence import answer_key


def critic_outputs(answers,bank,pair_enabled,same_single_box,tolerance=1e-6):
    ll=np.asarray(bank,dtype=np.float64)
    if ll.shape!=(3,3,3) or len(answers)!=3 or not np.isfinite(ll).all():
        raise ValueError("Invalid probability bank")
    keys=[answer_key(answer) for answer in answers]
    views=[0]+([] if same_single_box else [1])+([2] if pair_enabled else [])
    margin=ll-ll[:,:,[0]]
    real=margin[:,0,:]
    blur=real-margin[:,1,:]
    shuffle=real-margin[:,2,:]
    evidence=(blur+shuffle)/2
    disagreement=np.abs(blur-shuffle)/2
    weight=np.abs(evidence)/(np.abs(evidence)+disagreement+1e-12)
    adaptive=real+weight*evidence
    values={"shared_mean":real[views].mean(axis=0),"shared_median":np.median(real[views],axis=0),
        "shared_contrast":(real+evidence)[views].mean(axis=0),
        "shared_adaptive":adaptive[views].mean(axis=0)}
    plausible=values["shared_adaptive"].copy()
    plausible[values["shared_mean"]<=tolerance]=0
    values["plausible_adaptive"]=plausible
    cross=np.zeros(3)
    cross_adaptive=np.zeros(3)
    for i in [1,2]:
        critics=[j for j in views if j!=i]
        if critics:
            cross[i]=real[critics,i].mean()
            cross_adaptive[i]=adaptive[critics,i].mean()
    values["cross_critic"]=cross
    values["cross_critic_adaptive"]=cross_adaptive
    def choose(score):
        score=np.asarray(score).copy()
        score[0]=0
        for i in [1,2]:
            if not keys[i] or keys[i]==keys[0]:
                score[i]=0
        best=int(np.argmax(score))
        return best if score[best]>tolerance else 0
    selected={name:choose(score) for name,score in values.items()}
    winner=int(np.argmax([ll[i,0,i] for i in range(3)]))
    # A joint view contains both regions but less detail per crop. It is not
    # an oracle or guaranteed information superset. Require positive rival
    # preference with visual support, rather than veto on missing evidence.
    rival=int(np.argmax(ll[2,0])) if pair_enabled else winner
    veto=False
    rival_support=[]
    if pair_enabled and winner!=2 and keys[rival]!=keys[winner]:
        differences=ll[2,:,rival]-ll[2,:,winner]
        rival_support=[float(differences[0]),float(differences[0]-differences[1]),float(differences[0]-differences[2])]
        veto=min(rival_support)>tolerance
    selected["joint_critic"]=rival if veto else winner
    return selected,{"unique_view_indices":views,"scores":{name:score.tolist() for name,score in values.items()},
        "confidence_winner":winner,"joint_rival":rival,"joint_rival_support":rival_support,"joint_veto":veto,
        "scope":"cross-view and corruption-disagreement heuristics; not calibrated correctness or causal identification"}
