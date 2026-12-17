"""Freeze and run all eight universal ablations, dev81 before four dev501 shards."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,shutil,subprocess,sys,threading,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
tag='universal_v2'
data=root/'data'/tag;data.mkdir(exist_ok=False)
cfg=root/'configs/universal_guidance_v2.json'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
records=lambda p:[json.loads(s) for s in Path(p).read_text().splitlines()]
paths=['scripts/research_universal_v2.py','tracecrop/universal_guidance.py','tracecrop/decoder_guidance.py','tracecrop/decoder_guidance_v2.py']
paths += [p.relative_to(root).as_posix() for p in (root/'tracecrop').glob('*universal*.py') if p.relative_to(root).as_posix() not in paths]
rows=(root/'data/fresh_validation500/questions.jsonl').read_text().splitlines();assert len(rows)==501
jobs=[]
for i in range(4):
    q=data/f'dev501_part{i}.jsonl';q.write_text('\n'.join(rows[i*501//4:(i+1)*501//4])+'\n')
    jobs.append((f'dev501_part{i}',q,root/'data/fresh_validation500/ground_truth.jsonl'))
plan={'phase':'Previously unblinded development; no independent confirmation','files':{p:sha(root/p) for p in paths},'config_sha256':sha(cfg),
    'methods':['original','mass_only','ABC_v1_single','ABC_multilayer_nomass','ABC_mass_multilayer'],'all_methods_run_regardless_of_dev81_ranking':True,
    'gpu_policy':'Any idle GPU with >=20000MiB free, utilization<=10%; do not terminate other processes',
    'questions_sha256':{**{n:sha(q) for n,q,_ in jobs},'dev81':sha(root/'data/research_split/dev/questions.jsonl')},'labels_never_enter_inference':True,
    'stopping_rule':'Complete dev81 then all dev501 fragments before grading; no ranking-based stop'}
(data/'plan.json').write_text(json.dumps(plan,indent=2));print(json.dumps({'stage':'frozen',**plan}),flush=True)
lock=threading.Lock();leased=set()
def acquire():
    while True:
        with lock:
            lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
            for line in lines:
                gpu,free,util=map(int,line.split(','))
                if gpu not in leased and free>=20000 and util<=10:
                    leased.add(gpu);return gpu
        time.sleep(10)
def run(script,*args,**kw): subprocess.run([sys.executable,str(root/'scripts'/script),*map(str,args)],cwd=root,check=True,**kw)
model='/mnt/hys/work/Mcot/models/Qwen2.5-VL-3B-Instruct'
def check_frozen():
    assert sha(cfg)==plan['config_sha256']
    assert all(sha(root/p)==h for p,h in plan['files'].items())
def execute(job):
    name,q,labels=job;check_frozen();gpu=acquire();out=root/'outputs'/f'{tag}_{name}'
    print(json.dumps({'stage':'started','name':name,'gpu':gpu}),flush=True)
    try:
        with (root/f'{tag}_{name}.log').open('x') as log:
            run('run_isolated.py','--runner','research_universal_v2','--questions',q,'--model',model,'--upstream',root/'external/mllms_know',
                '--output',out,'--config',cfg,'--deny-probe',labels,'--deny-probe',root/'data/textvqa_official/val.json',
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'2','HF_HUB_OFFLINE':'1'},stdout=log,stderr=subprocess.STDOUT)
    finally:
        with lock: leased.remove(gpu)
    check_frozen();assert [r['sample_id'] for r in records(out/'predictions.jsonl')]==[r['sample_id'] for r in records(q)]
    print(json.dumps({'stage':'inference_completed','name':name}),flush=True);return out
def grade_export(source,name,labels):
    run('evaluate_universal_v2.py','--predictions',source/'predictions.jsonl','--labels',labels,'--reference',root/'external/m4c_evaluators.py','--output',source/'scores.json')
    target=root/'reports'/tag/name;target.mkdir(parents=True,exist_ok=False)
    for f in ['manifest.json','isolation.json','predictions.jsonl','scores.json']: shutil.copyfile(source/f,target/f)
    index=[{'path':p.relative_to(source).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(source.rglob('*')) if p.is_file()]
    (target/'artifact_index.json').write_text(json.dumps(index,indent=2))
devq=root/'data/research_split/dev/questions.jsonl';devlabels=devq.parent/'ground_truth.jsonl'
dev=execute(('dev81',devq,devlabels))
with ThreadPoolExecutor(max_workers=4) as pool: sources=list(pool.map(execute,jobs))
merged=root/'outputs'/f'{tag}_dev501';merged.mkdir(exist_ok=False);combined=[];proofs=[]
manifest=read(sources[0]/'manifest.json')
for source in sources:
    m=read(source/'manifest.json')
    for key in ['config','runner_sha256','module_sha256']:
        if key in manifest: assert m[key]==manifest[key]
    fragment=records(source/'predictions.jsonl')
    for i,row in enumerate(fragment):
        if (source/str(i)).exists(): shutil.copytree(source/str(i),merged/str(len(combined)))
        combined.append(row)
    proofs.append({'source':str(source),'predictions_sha256':sha(source/'predictions.jsonl'),'isolation':read(source/'isolation.json')})
assert [r['sample_id'] for r in combined]==[json.loads(s)['sample_id'] for s in rows]
(merged/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in combined))
manifest.update({'questions_sha256':sha(root/'data/fresh_validation500/questions.jsonl'),'shards':proofs})
(merged/'manifest.json').write_text(json.dumps(manifest,indent=2));(merged/'isolation.json').write_text(json.dumps({'shard_reports':[p['isolation'] for p in proofs]},indent=2))
grade_export(dev,'dev81',devlabels)
grade_export(merged,'dev501',root/'data/fresh_validation500/ground_truth.jsonl')
shutil.copyfile(data/'plan.json',root/'reports'/tag/'plan.json')
print(json.dumps({'stage':'completed','samples':[81,501],'methods':5}),flush=True)
