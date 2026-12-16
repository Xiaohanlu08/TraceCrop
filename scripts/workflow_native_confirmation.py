"""Unchanged native V7 bank and V8 replay on newly frozen image groups."""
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
data=root/"data/native_evidence_confirmation1000"
while not (data/"image_provenance.json").is_file():
    time.sleep(10)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
protocol=root/"configs/native_evidence_confirmation.json"
policy=read(protocol)
selection=read(data/"selection.json")
exclusion=read(root/"data/native_evidence_confirmation_exclusion.json")
assert not set(selection["image_ids"])&set(exclusion["image_ids"])
provenance=read(data/"image_provenance.json")["images"]
prior=set(exclusion["prior_image_sha256"])
prior.update(sha(p) for p in Path("/mnt/hys/work/Mcot/data/source/VisReasonResolved/textvqa").glob("*.jpg"))
fresh={p["image_sha256"] for p in provenance}
assert len(fresh)==len(provenance) and not prior&fresh
assert all(sha(data/"images"/(p["image_id"]+".jpg"))==p["image_sha256"] for p in provenance)
questions=(data/"questions.jsonl").read_text().splitlines()
assert len(questions)==selection["selected_questions"]>=1000
staging=data/"shards"
staging.mkdir(exist_ok=False)
paths=[]
for i in range(5):
    path=staging/("part"+str(i)+".jsonl")
    path.write_text("\n".join(questions[i*len(questions)//5:(i+1)*len(questions)//5])+"\n")
    paths.append(path)
files=["scripts/research_v7.py","scripts/research_v8.py","tracecrop/visual_evidence.py","tracecrop/evidence_critic.py",
    "tracecrop/attention.py","configs/visual_evidence_v7_dev.json","configs/evidence_critic_v8_dev.json"]
plan={"phase":"frozen untouched image-disjoint confirmation","samples":len(questions),"images":len(fresh),
    "prior_image_hashes":len(prior),"prior_id_overlap":0,"prior_sha256_overlap":0,
    "policy_sha256":sha(protocol),"selection_sha256":sha(data/"selection.json"),"questions_sha256":sha(data/"questions.jsonl"),
    "frozen_files":{p:sha(root/p) for p in files},"source_policy_unchanged_from_development":True,
    "selected_candidates":policy["selected_candidates"],"primary_contrasts":policy["primary_contrasts"],"family_size":5,
    "gpu_pool":[1,3,4,5,7],"gpu6_excluded":True,"stopping_rule":"complete all frozen IDs; no accuracy-based stop"}
(data/"plan.json").write_text(json.dumps(plan,indent=2))
print(json.dumps({"stage":"frozen_before_inference",**plan}),flush=True)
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
def task(i):
    questions=paths[i]
    with (root/("native_confirm_part"+str(i)+"_parity.log")).open("x") as log:
        run("check_pil_input_parity.py","--questions",questions,"--model",model,"--upstream",root/"external/mllms_know",
            "--output",data/("part"+str(i)+"_parity.json"),env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"2"},stdout=log,stderr=subprocess.STDOUT)
    gpu=acquire()
    output=root/"outputs"/("native_confirm_bank_part"+str(i))
    print(json.dumps({"stage":"started","part":i,"gpu":gpu}),flush=True)
    try:
        with (root/("native_confirm_part"+str(i)+".log")).open("x") as log:
            run("run_isolated.py","--runner","research_v7","--questions",questions,"--model",model,
                "--upstream",root/"external/mllms_know","--config",root/"configs/visual_evidence_v7_dev.json","--output",output,
                "--deny-probe",data/"ground_truth.jsonl","--deny-probe",root/"data/textvqa_official/val.json",
                env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"2","HF_HUB_OFFLINE":"1"},stdout=log,stderr=subprocess.STDOUT)
    finally:
        with lock:
            leased.remove(gpu)
    assert all(sha(root/path)==digest for path,digest in plan["frozen_files"].items())
    print(json.dumps({"stage":"part_completed","part":i}),flush=True)
    return output
with ThreadPoolExecutor(max_workers=5) as pool:
    sources=list(pool.map(task,range(5)))
bank=root/"outputs/native_confirm_bank"
bank.mkdir(exist_ok=False)
rows=[]
source_proofs=[]
base=read(sources[0]/"manifest.json")
for i,source in enumerate(sources):
    current=read(source/"manifest.json")
    for key in ["config","runner_sha256","module_sha256","generation_config","generation_overrides","model_provenance"]:
        assert current[key]==base[key]
    assert current["questions_sha256"]==sha(paths[i])
    fragment=[json.loads(line) for line in (source/"predictions.jsonl").read_text().splitlines()]
    assert len(fragment)==len(paths[i].read_text().splitlines())
    for j,row in enumerate(fragment):
        shutil.copytree(source/str(j),bank/str(len(rows)))
        rows.append(row)
    source_proofs.append({"source":str(source),"predictions_sha256":sha(source/"predictions.jsonl"),"isolation":read(source/"isolation.json")})
assert [r["sample_id"] for r in rows]==[json.loads(line)["sample_id"] for line in questions]
(bank/"predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
base.update({"questions_sha256":sha(data/"questions.jsonl"),"shards":source_proofs,
    "evaluation_scope":"frozen image-disjoint native-resolution confirmation; no development tuning or SOTA claim"})
(bank/"manifest.json").write_text(json.dumps(base,indent=2))
(bank/"isolation.json").write_text(json.dumps({"shard_reports":[s["isolation"] for s in source_proofs]},indent=2))
replay=root/"outputs/native_confirm_replay"
run("run_isolated.py","--runner","research_v8","--questions",data/"questions.jsonl","--model",model,
    "--upstream",root/"external/mllms_know","--config",root/"configs/evidence_critic_v8_dev.json","--output",replay,
    "--bank",bank/"predictions.jsonl","--deny-probe",data/"ground_truth.jsonl","--deny-probe",root/"data/textvqa_official/val.json",
    env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"2"})
for source in [bank,replay]:
    run("evaluate_v7.py","--predictions",source/"predictions.jsonl","--labels",data/"ground_truth.jsonl",
        "--reference",root/"external/m4c_evaluators.py","--output",source/"scores.json")
run("analyze_native_confirmation.py","--predictions",replay/"predictions.jsonl","--scores",replay/"scores.json",
    "--protocol",protocol,"--output",replay/"primary_contrasts.json")
destination=root/"reports/native_evidence_confirmation"
destination.mkdir(parents=True,exist_ok=False)
for name,source in [("bank",bank),("replay",replay)]:
    target=destination/name
    target.mkdir()
    for filename in ["predictions.jsonl","manifest.json","isolation.json","scores.json"]:
        shutil.copyfile(source/filename,target/filename)
    if name=="replay":
        shutil.copyfile(source/"primary_contrasts.json",target/"primary_contrasts.json")
    index=[{"path":p.relative_to(source).as_posix(),"bytes":p.stat().st_size,"sha256":sha(p)} for p in sorted(source.rglob("*")) if p.is_file()]
    (target/"artifact_index.json").write_text(json.dumps(index,indent=2))
for filename in ["selection.json","plan.json","image_provenance.json"]:
    shutil.copyfile(data/filename,destination/filename)
print(json.dumps({"stage":"completed","samples":len(rows),"images":len(fresh),"family_size":5}),flush=True)
