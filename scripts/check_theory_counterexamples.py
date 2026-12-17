"""Finite probability examples, not VLM accuracy or a new inference method."""
import itertools
import json
import math
from pathlib import Path

def entropy(ps):
    return -sum(p*math.log2(p) for p in ps if p>0)

def information(rows,indices):
    # Last coordinate before weight is the target; observations are indices.
    joint={}; px={}; py={}
    for values,p in rows:
        x=tuple(values[i] for i in indices); y=values[-1]
        joint[x,y]=joint.get((x,y),0)+p
        px[x]=px.get(x,0)+p;py[y]=py.get(y,0)+p
    return sum(p*math.log2(p/(px[x]*py[y])) for (x,y),p in joint.items() if p)

rows=[]
for a,b in itertools.product(range(2),repeat=2):
    y=a^b
    for c in range(2):
        rows.append(((a,b,c,y),.25*(.75 if c==y else .25)))
ia,ib,ic=(information(rows,[i]) for i in range(3))
iab=information(rows,[0,1]); iac=information(rows,[0,2])
assert abs(ia)<1e-12 and abs(ib)<1e-12 and abs(iab-1)<1e-12
assert ic>0 and abs(iac-ic)<1e-12

prior_entropy=entropy([.9,.1])
expected_entropy=.2*entropy([.5,.5])+.8*entropy([1,0])
assert expected_entropy<prior_entropy<1
prior_risk=.1; expected_risk=.2*.5+.8*0
assert abs(prior_risk-expected_risk)<1e-12

# A duplicated signal remains available through the untouched global branch.
f=lambda global_bit,local_bit:int(bool(global_bit or local_bit))
assert f(1,1)==f(1,0) and f(0,0)!=f(1,1)

# Bounded-loss risk difference cannot change by more than 2*TV.
simplex=[(a/4,b/4,(4-a-b)/4) for a in range(5) for b in range(5-a)]
checks=0;accepted=0
for p,q in itertools.product(simplex,repeat=2):
    tv=.5*sum(abs(x-y) for x,y in zip(p,q))
    for old,new in itertools.permutations(range(3),2):
        estimated=q[new]-q[old]; actual=p[new]-p[old]
        assert abs(estimated-actual)<=2*tv+1e-12
        if estimated>2*tv+1e-12:
            assert actual>0;accepted+=1
        checks+=1

report={
    'scope':'Exact finite probability constructions and finite-grid checks only; no new VLM evaluation or novelty claim',
    'status':'passed',
    'xor':{'single_A_information_bits':ia,'single_B_information_bits':ib,'pair_AB_information_bits':iab,
        'distractor_C_information_bits':ic,'greedy_C_then_A_information_bits':iac,'optimal_AB_information_bits':iab,
        'meaning':'Per-region greedy information selection can fail without submodularity'},
    'information_vs_decision':{'prior_entropy_bits':prior_entropy,'expected_posterior_entropy_bits':expected_entropy,
        'ambiguous_outcome_probability':.2,'ambiguous_outcome_entropy_bits':1,
        'prior_zero_one_risk':prior_risk,'expected_posterior_zero_one_risk':expected_risk,
        'meaning':'Positive expected information gain need not strictly lower zero-one Bayes risk; a realized posterior entropy can increase'},
    'confidence_misspecification':{'true_P_answer_1':.7,'plausible_model_P_answer_1':.7,'confident_wrong_model_P_answer_1':.01,
        'plausible_model_risk':.3,'confident_wrong_model_risk':.7,
        'meaning':'Entropy minimization over misspecified model outputs does not establish accuracy improvement'},
    'global_leakage':{'real_output':f(1,1),'local_only_removal_output':f(1,0),'all_branches_removal_output':f(0,0),
        'meaning':'Crop-only ablation does not identify image-content necessity when evidence remains globally'},
    'bounded_risk':{'three_class_grid_pairs_and_decisions':checks,'accepted_robust_flips':accepted,
        'assumption':'True posterior p is in the stated TV ball around q; the radius is NOT known for our VLM',
        'meaning':'Predicted improvement exceeding 2*TV guarantees improvement under this assumption; grid checks are not the analytic proof'},
}
root=Path(__file__).resolve().parents[1]
(root/'reports/THEORY_COUNTEREXAMPLES.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
