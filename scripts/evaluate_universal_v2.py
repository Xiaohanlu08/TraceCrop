"""Independent MMF grading of eight universal components on development only."""
import argparse,hashlib,importlib.util,json,random,statistics
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
for key in ['predictions','labels','reference','output']: p.add_argument('--'+key,required=True)
a=p.parse_args()
read=lambda f:json.loads(Path(f).read_text())
rows=[json.loads(s) for s in Path(a.predictions).read_text().splitlines()]
labels={r['sample_id']:r['labels'] for r in [json.loads(s) for s in Path(a.labels).read_text().splitlines()]}
assert len(rows)==len(labels)==len({r['sample_id'] for r in rows})
assert set(labels)=={r['sample_id'] for r in rows}
reference=Path(a.reference)
assert hashlib.sha256(reference.read_bytes()).hexdigest()=='e10a99e15c4658f8d0d83a05cc536c835922e701171fce0016718bec021b8c0a'
spec=importlib.util.spec_from_file_location('mmf_reference',reference);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
evaluator=module.TextVQAAccuracyEvaluator()
manifest=read(Path(a.predictions).parent/'manifest.json')
names=[x if isinstance(x,str) else x['name'] for x in manifest['config']['methods']]
assert len(names)==len(set(names)) and 'original' in names and set(names)==set(rows[0]['predictions'])
scores={n:[] for n in names};groups={}
for i,row in enumerate(rows):
    assert row['status']=='ok' and set(row['predictions'])==set(names)
    groups.setdefault(row['image_sha256'],[]).append(i)
    for n in names:
        pred=row['predictions'][n]
        assert pred['status']=='ok', 'Resolve engineering failures rather than silently drop them'
        scores[n].append(evaluator.eval_pred_list([{'pred_answer':pred['answer'],'gt_answers':labels[row['sample_id']]}]))
blocks=list(groups.values());sizes=np.asarray([len(x) for x in blocks])
sums=np.asarray([[sum(scores[n][i] for i in indices) for n in names] for indices in blocks])
rng=random.Random(20261216)
draws=np.stack([np.bincount(rng.choices(range(len(blocks)),k=len(blocks)),minlength=len(blocks)) for _ in range(5000)])
boot=(draws@sums)/(draws@sizes)[:,None]
contrasts={}
full='ABC_mass_multilayer'
pairs=[(n,'original') for n in names if n!='original']
pairs += [(full,n) for n in names if n not in ['original',full]] if full in names else []
for x,y in pairs:
    delta=np.asarray(scores[x])-np.asarray(scores[y]);bs=np.sort(100*(boot[:,names.index(x)]-boot[:,names.index(y)]))
    contrasts[x+' minus '+y]={'delta_pp':100*float(delta.mean()),'exploratory_image_cluster_95_percent_pp':[float(bs[124]),float(bs[4874])],
        'improved_samples':int((delta>0).sum()),'degraded_samples':int((delta<0).sum())}
report={'scope':'Previously unblinded development; no independent confirmation or novelty claim','samples':len(rows),'unique_images':len(groups),
    'metric':'MMF standard TextVQA soft VQA','accuracy_percent':{n:100*statistics.mean(s) for n,s in scores.items()},'contrasts':contrasts,
    'per_sample_scores':{r['sample_id']:{n:scores[n][i] for n in names} for i,r in enumerate(rows)},
    'predictions_sha256':hashlib.sha256(Path(a.predictions).read_bytes()).hexdigest()}
Path(a.output).write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ['samples','accuracy_percent','contrasts']}),flush=True)
