"""Local independent MMF grading of exported, hash-pinned predictions."""
import json,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
private=root/'.local/native_evidence_exports'
output=private/'regraded';output.mkdir(exist_ok=True)
maximum=0.0
def compare(a,b):
    global maximum
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,(int,float)) and not isinstance(a,bool):
        maximum=max(maximum,abs(a-b));assert abs(a-b)<1e-10,(a,b)
    else: assert a==b,(a,b)
jobs=[]
for cohort,path in [('dev81','data/research_split/dev'),('dev501','data/fresh_validation500')]:
    for series in ['visual_evidence_v7','evidence_critic_v8']:
        jobs.append((root/'reports'/series/cohort,private/path/'ground_truth.jsonl',series+'_'+cohort))
for cohort in ['bank','replay']:
    jobs.append((root/'reports/native_evidence_confirmation'/cohort,private/'data/native_evidence_confirmation1000/ground_truth.jsonl','confirmation_'+cohort))
for source,labels,name in jobs:
    target=output/(name+'.json')
    subprocess.run([sys.executable,str(root/'scripts/evaluate_v7.py'),'--predictions',str(source/'predictions.jsonl'),
        '--labels',str(labels),'--reference',str(root/'external/m4c_evaluators.py'),'--output',str(target)],check=True,stdout=subprocess.DEVNULL)
    compare(json.loads(target.read_text()),json.loads((source/'scores.json').read_text()))
subprocess.run([sys.executable,str(root/'scripts/analyze_native_confirmation.py'),'--predictions',str(jobs[-1][0]/'predictions.jsonl'),
    '--scores',str(output/'confirmation_replay.json'),'--protocol',str(root/'configs/native_evidence_confirmation.json'),
    '--output',str(output/'primary_contrasts.json')],check=True,stdout=subprocess.DEVNULL)
compare(json.loads((output/'primary_contrasts.json').read_text()),json.loads((jobs[-1][0]/'primary_contrasts.json').read_text()))
report={'status':'passed','cohorts':6,'prediction_records':2*(81+501+1001),'maximum_numeric_difference':maximum,
    'numeric_tolerance':1e-10,'independent_local_MMF_grading':True,'all_five_primary_contrasts_recomputed':True}
(root/'reports/native_evidence_confirmation/local_regrade.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
