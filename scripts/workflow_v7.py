"""Run every frozen fixed-resolution evidence hypothesis on both dev cohorts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

root=Path(__file__).resolve().parents[1]
data=root/"data/visual_evidence_v7"
data.mkdir(exist_ok=False)
cfg=root/"configs/visual_evidence_v7_dev.json"
runner=root/"scripts/research_v7.py"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=(root/"data/fresh_validation500/questions.jsonl").read_text().splitlines()
assert len(rows)==501
jobs=[("dev81",root/"data/research_split/dev/questions.jsonl",root/"data/research_split/dev/ground_truth.jsonl")]
for i in range(4):
    path=data/("dev501_shard"+str(i)+".jsonl")
    path.write_text("\n".join(rows[i*501//4:(i+1)*501//4])+"\n")
    jobs.append(("dev501_shard"+str(i),path,root/"data/fresh_validation500/ground_truth.jsonl"))
modules=["tracecrop/visual_evidence.py","tracecrop/attention.py"]
plan={"phase":"previously unblinded development, not independent confirmation","global_cap":256,
    "config_sha256":sha(cfg),"runner_sha256":sha(runner),"module_sha256":{p:sha(root/p) for p in modules},
    "jobs":[{"name":name,"questions_sha256":sha(path),"samples":len(path.read_text().splitlines())} for name,path,_ in jobs],
    "all_locked_methods_run_on_both_cohorts_regardless_of_dev81_ranking":True,
    "gpu_pool":[1,3,4,5,7],"gpu6_excluded":True,"min_free_mib":18000,"max_util_before_start":15,
    "extra_probe_compute_explicitly_accounted":True,"labels_never_enter_inference":True}
(data/"plan.json").write_text(json.dumps(plan,indent=2))
print(json.dumps({"stage":"frozen",**plan}),flush=True)
lock=threading.Lock()
leased=set()
def acquire():
    while True:
        with lock:
            state=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
            options={int(line.split(",")[0]):list(map(int,line.split(",")[1:])) for line in state.splitlines()}
            for gpu in plan["gpu_pool"]:
                free,util=options[gpu]
                if gpu not in leased and free>=18000 and util<=15:
                    leased.add(gpu)
                    return gpu
        time.sleep(10)
def run(script,*args,**kwargs):
    subprocess.run([sys.executable,str(root/"scripts"/script),*map(str,args)],cwd=root,check=True,**kwargs)
model="/mnt/hys/work/Mcot/models/Qwen2.5-VL-3B-Instruct"
def job(spec):
    name,questions,labels=spec
    with (root/("evidence_v7_"+name+"_parity.log")).open("x") as log:
        run("check_pil_input_parity.py","--questions",questions,"--model",model,"--upstream",root/"external/mllms_know",
            "--output",data/(name+"_parity.json"),env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"2"},stdout=log,stderr=subprocess.STDOUT)
    gpu=acquire()
    output=root/"outputs"/("evidence_v7_"+name)
    print(json.dumps({"stage":"started","name":name,"gpu":gpu}),flush=True)
    try:
        with (root/("evidence_v7_"+name+".log")).open("x") as log:
            run("run_isolated.py","--runner","research_v7","--questions",questions,"--model",model,
                "--upstream",root/"external/mllms_know","--output",output,"--config",cfg,"--deny-probe",labels,
                env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"2","HF_HUB_OFFLINE":"1"},stdout=log,stderr=subprocess.STDOUT)
    finally:
        with lock:
            leased.remove(gpu)
    assert sha(runner)==plan["runner_sha256"] and sha(cfg)==plan["config_sha256"]
    assert all(sha(root/p)==digest for p,digest in plan["module_sha256"].items())
    print(json.dumps({"stage":"inference_completed","name":name}),flush=True)
    return name,output
with ThreadPoolExecutor(max_workers=5) as pool:
    outputs=dict(pool.map(job,jobs))
merged=root/"outputs/evidence_v7_dev501"
merged.mkdir(exist_ok=False)
combined=[]
sources=[]
base=None
for i in range(4):
    source=outputs["dev501_shard"+str(i)]
    predictions=[json.loads(line) for line in (source/"predictions.jsonl").read_text().splitlines()]
    assert len(predictions)==len((data/("dev501_shard"+str(i)+".jsonl")).read_text().splitlines())
    manifest=json.loads((source/"manifest.json").read_text())
    if base is None:
        base=manifest
    for key in ["config","runner_sha256","module_sha256","generation_config","generation_overrides","model_provenance"]:
        assert base[key]==manifest[key]
    for j,row in enumerate(predictions):
        shutil.copytree(source/str(j),merged/str(len(combined)))
        combined.append(row)
    sources.append({"source":str(source),"predictions_sha256":sha(source/"predictions.jsonl"),"isolation":json.loads((source/"isolation.json").read_text())})
assert [r["sample_id"] for r in combined]==[json.loads(line)["sample_id"] for line in rows]
(merged/"predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in combined))
base["questions_sha256"]=sha(root/"data/fresh_validation500/questions.jsonl")
base["shards"]=sources
(merged/"manifest.json").write_text(json.dumps(base,indent=2))
(merged/"isolation.json").write_text(json.dumps({"shard_reports":[s["isolation"] for s in sources]},indent=2))
for name,labels in [("dev81",root/"data/research_split/dev/ground_truth.jsonl"),("dev501",root/"data/fresh_validation500/ground_truth.jsonl")]:
    source=outputs["dev81"] if name=="dev81" else merged
    run("evaluate_v7.py","--predictions",source/"predictions.jsonl","--labels",labels,"--reference",root/"external/m4c_evaluators.py","--output",source/"scores.json")
    destination=root/"reports/visual_evidence_v7"/name
    destination.mkdir(parents=True,exist_ok=False)
    for filename in ["predictions.jsonl","manifest.json","isolation.json","scores.json"]:
        shutil.copyfile(source/filename,destination/filename)
    index=[{"path":p.relative_to(source).as_posix(),"bytes":p.stat().st_size,"sha256":sha(p)} for p in sorted(source.rglob("*")) if p.is_file()]
    (destination/"artifact_index.json").write_text(json.dumps(index,indent=2))
print(json.dumps({"stage":"completed","cohorts":[81,501],"method_count":13}),flush=True)
