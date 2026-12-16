"""Freeze and run all V6 development ablations; never select on dev81 first."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
data=root/"data/region_v6"
data.mkdir(exist_ok=False)
cfg=root/"configs/region_v6_dev.json"
runner=root/"scripts/research_v6.py"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=(root/"data/fresh_validation500/questions.jsonl").read_text().splitlines()
assert len(rows)==501
parts=[]
for i in range(3):
    path=data/("dev501_shard"+str(i)+".jsonl")
    path.write_text("\n".join(rows[i*167:(i+1)*167])+"\n")
    parts.append(path)
jobs=[("dev81",root/"data/research_split/dev/questions.jsonl",1,root/"data/research_split/dev/ground_truth.jsonl")]
jobs.extend(("dev501_shard"+str(i),p,gpu,root/"data/fresh_validation500/ground_truth.jsonl") for i,(p,gpu) in enumerate(zip(parts,[3,4,5])))
plan={"phase":"already unblinded development; no new test consumed","config_sha256":sha(cfg),"runner_sha256":sha(runner),
    "module_sha256":{name:sha(root/name) for name in ["tracecrop/region_constraints.py","tracecrop/cached_multilayer.py","tracecrop/cached_inference.py"]},
    "jobs":[{"name":name,"gpu":gpu,"questions_sha256":sha(q)} for name,q,gpu,_ in jobs],
    "all_locked_candidates_run_on_both_cohorts_regardless_of_dev81_ranking":True,"gpu6_excluded":True}
(data/"plan.json").write_text(json.dumps(plan,indent=2))
print(json.dumps({"stage":"frozen",**plan}),flush=True)
def run(script,*args,**kwargs):
    subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,args)],check=True,cwd=root,**kwargs)
model="/mnt/hys/work/Mcot/models/Qwen2.5-VL-3B-Instruct"
def job(spec):
    name,questions,gpu,labels=spec
    # Check unchanged PIL path against legacy PNG before every new shard.
    with (root/("region_v6_"+name+"_parity.log")).open("x") as log:
        run("check_pil_input_parity.py","--questions",questions,"--model",model,"--upstream",root/"external/mllms_know",
            "--output",data/(name+"_parity.json"),env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"2"},stdout=log,stderr=subprocess.STDOUT)
    # Wait for an idle slot; never stop preexisting jobs.
    import time
    while True:
        state=subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
        free,util=map(int,state.strip().split(","))
        if free>=18000 and util<=15:
            break
        time.sleep(10)
    output=root/"outputs"/("region_v6_"+name)
    print(json.dumps({"stage":"started","name":name,"gpu":gpu}),flush=True)
    with (root/("region_v6_"+name+".log")).open("x") as log:
        run("run_isolated.py","--runner","research_v6","--questions",questions,"--model",model,"--upstream",root/"external/mllms_know",
            "--output",output,"--config",cfg,"--deny-probe",labels,
            env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"2","HF_HUB_OFFLINE":"1"},stdout=log,stderr=subprocess.STDOUT)
    assert sha(runner)==plan["runner_sha256"] and sha(cfg)==plan["config_sha256"]
    print(json.dumps({"stage":"inference_completed","name":name}),flush=True)
    return name,output
with ThreadPoolExecutor(max_workers=4) as pool:
    outputs=dict(pool.map(job,jobs))
merged=root/"outputs/region_v6_dev501"
merged.mkdir(exist_ok=False)
combined=[]
sources=[]
for i in range(3):
    source=outputs["dev501_shard"+str(i)]
    predictions=[json.loads(line) for line in (source/"predictions.jsonl").read_text().splitlines()]
    assert len(predictions)==167
    for j,row in enumerate(predictions):
        shutil.copytree(source/str(j),merged/str(i*167+j))
        combined.append(row)
    sources.append({"source":str(source),"predictions_sha256":sha(source/"predictions.jsonl"),"isolation":json.loads((source/"isolation.json").read_text())})
assert [r["sample_id"] for r in combined]==[json.loads(line)["sample_id"] for line in rows]
(merged/"predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in combined))
manifest=json.loads((outputs["dev501_shard0"]/"manifest.json").read_text())
manifest["questions_sha256"]=sha(root/"data/fresh_validation500/questions.jsonl")
manifest["shards"]=sources
(merged/"manifest.json").write_text(json.dumps(manifest,indent=2))
(merged/"isolation.json").write_text(json.dumps({"shard_reports":[s["isolation"] for s in sources]},indent=2))
for name,labels in [("dev81",root/"data/research_split/dev/ground_truth.jsonl"),("dev501",root/"data/fresh_validation500/ground_truth.jsonl")]:
    source=outputs["dev81"] if name=="dev81" else merged
    run("evaluate_v6.py","--predictions",source/"predictions.jsonl","--labels",labels,"--reference",root/"external/m4c_evaluators.py","--output",source/"scores.json")
    destination=root/"reports/region_v6"/name
    destination.mkdir(parents=True,exist_ok=False)
    for file in ["predictions.jsonl","manifest.json","isolation.json","scores.json"]:
        shutil.copyfile(source/file,destination/file)
    inventory=[{"path":p.relative_to(source).as_posix(),"bytes":p.stat().st_size,"sha256":sha(p)} for p in sorted(source.rglob("*")) if p.is_file()]
    (destination/"artifact_index.json").write_text(json.dumps(inventory,indent=2))
print(json.dumps({"stage":"completed","cohorts":[81,501]}),flush=True)
